"""Complete-budget evaluation for a single whole-shift decision."""

from collections import defaultdict
from time import monotonic_ns, process_time_ns

from . import dependency as dep
from . import tail_decision as tail
from .io import digest, encoded, read


def construct(bridge, version, seed, cutoff, hints=None, *, spread=False):
    budget = dep.budget(cutoff)
    return bridge.call("seed_shift", version=version, seed=seed, spread=spread, hints=hints,
                       us=budget["us"], deadline_ns=budget["deadline_ns"])


def agreement(hints, routes):
    if not hints:
        return None
    owners = {t: a for a, route in enumerate(routes) for t in route}
    used = [(owners[t], choices) for t, choices in hints["vehicles"] if t in owners and choices]
    return {"group_count": len(hints["vehicles"]), "initial_assigned": len(used),
            "top1": sum(owner == choices[0] for owner, choices in used),
            "top3": sum(owner in choices[:3] for owner, choices in used)}


def repair_from_seed(bridge, version, seed, cutoff, settings, plan):
    repair_ms = plan["repair_ms"] if plan else settings["tail_ms"]
    tick = monotonic_ns()
    cutoff = min(cutoff, tick + repair_ms * 1_000_000)
    result = {"common": None, "menu": None}
    if plan and plan["preserve_ms"]:
        preserve_end = min(cutoff, tick + plan["preserve_ms"] * 1_000_000)
        preserve = tail.run_tail(bridge, version, preserve_end, settings, "short", record_order=False,
                                 reorder_preparation=True)
        result["preserve"] = preserve
        if preserve["last"] and preserve["last"]["deliverable"]:
            return result
    common_cutoff = min(cutoff, tick + repair_ms * 720_000)
    if monotonic_ns() < common_cutoff:
        result["common"] = bridge.call("repair_tail", version=version, seed=seed, rebuild=True, capacity_first=True,
                                       **dep.budget(common_cutoff))
    if not result["common"] or not result["common"]["deliverable"]:
        result["menu"] = tail.run_tail(bridge, version, cutoff, settings, "short", record_order=False)
    return result


def request(bridge, path, seed, budget_ms, cfg, *, model=None, spread=False,
            search_plan=None, select_search=None, capture_search=False):
    started = monotonic_ns()
    cpu_started = process_time_ns()
    worker = bridge.cpu_ns
    bridge.reset_timing()
    settings = cfg["measurement"]
    deadline = started + budget_ms * 1_000_000
    search_end = deadline - settings["reserve_ms"] * 1_000_000
    seed_end = min(search_end, started + int(budget_ms * 1_000_000 * settings["seed_fraction"]))
    tail_end = min(search_end, started + int(budget_ms * 1_000_000 * settings["tail_fraction"]))
    scene = read(path)
    frozen, version = scene["frozen_request"], scene["version"]
    if frozen.get("initialSolution"):
        raise ValueError("whole-shift evaluation starts from an empty plan")
    metrics = defaultdict(int)
    if model is not None:
        model.reset_memory()
    static = bridge.call("load_frozen", version=version, request=frozen)
    bridge.call("joint_begin", seed=seed)
    metrics["load_ns"] = monotonic_ns() - started
    hints = context = None
    if (select_search is not None or capture_search) and model is None:
        raise ValueError("search prediction requires the whole-shift model")
    if select_search is not None and search_plan is not None:
        raise ValueError("choose either fixed or predicted search")
    if model is not None:
        if select_search is not None or capture_search:
            hints, context = model.decide(frozen, static, metrics, search_context=True)
        else:
            hints = model.choose(frozen, static, metrics)
        if metrics["backbone_calls"] != 1:
            raise RuntimeError("one online whole-shift forward was expected")
    tick = monotonic_ns()
    formed = construct(bridge, version, seed, seed_end, hints, spread=spread)
    metrics["constructor_ns"] = monotonic_ns() - tick
    if not formed["stats"]["commits"] and monotonic_ns() < seed_end:
        cutoff = min(seed_end, monotonic_ns() + settings["initialization_fallback_ms"] * 1_000_000)
        tick = monotonic_ns()
        dep.construct(bridge, settings, cutoff, started, trace=False)
        metrics["fallback_ns"] += monotonic_ns() - tick
    initial = bridge.call("finish", version=version)
    first_candidate = first_verified = None
    initial_ns = monotonic_ns() - started
    if initial["deliverable"]:
        first_candidate = first_verified = initial_ns
    if select_search is not None:
        tick = monotonic_ns()
        search_plan = select_search(context, initial, len(frozen["problem"]["tickets"]), budget_ms)
        metrics["search_head_ns"] = monotonic_ns() - tick
    handoff = initial
    repair = None
    if not initial["deliverable"] and monotonic_ns() < tail_end:
        tick = monotonic_ns()
        repair = repair_from_seed(bridge, version, seed, tail_end, settings, search_plan)
        handoff = bridge.call("finish", version=version)
        metrics["repair_ns"] = monotonic_ns() - tick
        if handoff["deliverable"]:
            first_candidate = first_verified = monotonic_ns() - started
    # Continue from either feasible seed to measure quality at the full budget.
    tuning = ({key: search_plan[key] for key in ("strategy", "k_opt_depth")} if search_plan else None)
    native_entry, terminal = dep.native(bridge, version, seed, search_end, "working", tuning=tuning)
    if terminal["handoff"]["score"] != handoff["score"] or terminal["handoff"]["unassigned"] != handoff["unassigned"]:
        raise RuntimeError("native received a different verified plan")
    if first_verified is None:
        first_candidate, first_verified = dep.outcomes(
            terminal, dep.native_history_certifiable(frozen["problem"]), native_entry, None, None, started)
    if not terminal["oracle_ok"] or terminal["version"] != version:
        raise RuntimeError("whole-shift result failed independent verification")
    encoded(terminal)
    elapsed = monotonic_ns() - started
    memory = model.memory() if model is not None else {}
    cpu_ns = process_time_ns() - cpu_started
    worker_ns = None if worker is None or bridge.cpu_ns is None else bridge.cpu_ns - worker
    rpc = dict(bridge.timing)
    bridge.call("close")
    result = {"version": version, "seed": seed, "budget_ms": budget_ms, "spread": spread,
            "seed_data": formed, "initial": initial, "initial_ns": initial_ns,
            "model_prediction_sha256": digest(hints) if hints else None,
            "agreement": agreement(hints, initial["routes"]), "elapsed_ns": elapsed,
            "first_candidate_ns": first_candidate, "first_verified_ns": first_verified,
            "delivered": terminal["deliverable"] and elapsed <= budget_ms * 1_000_000,
            "timeout": elapsed > budget_ms * 1_000_000, "terminal": terminal, "repair": repair,
            "metrics": dict(metrics), "rpc": rpc, "cpu_ns": cpu_ns, "worker_cpu_ns": worker_ns, "memory": memory}
    if search_plan is not None:
        result["search_plan"] = search_plan
        result["native_entry_ns"] = (terminal["native"]["started_ns"] or native_entry) - started
    if capture_search:
        result["search_context"] = context.cpu().tolist()
    return result
