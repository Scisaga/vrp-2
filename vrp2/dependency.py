"""Shared request clock and decision loop for the cold-chain experiment."""

from collections import defaultdict
from time import monotonic_ns, process_time_ns

from scripts.historical_replay import native_history_certifiable

from .io import encoded, read

FEATURES = "sparse-dependency-v1"
ACTIONS = "joint-placement-v2"
TAIL_ACTION = "delivery-ejection-rebuild-v1"
CAPACITY_ACTION = "capacity-exchange-v1"
FOLLOWUP = "joint-rule-candidate-wall-clock-v1"
PHASES = ("construct", "repair")


def budget(deadline, limit=None):
    return {"deadline_ns": deadline, "us": max(0, (deadline - monotonic_ns()) // 1000), "limit": limit}


def menu(bridge, cutoff, repair=False, limit=None):
    return bridge.call("joint_menu", repair=repair, **budget(cutoff, limit))


def execute(bridge, candidate, cutoff, limit=None):
    return bridge.call("joint_execute", revision=candidate["revision"], request_id=candidate["request_id"],
                       candidate=candidate["id"],
                       **budget(cutoff, limit))


def construct(bridge, settings, cutoff, started, *, metrics=None, policy=None, case=None,
              step_hook=None, tick_limit=None, allow_repair=True, first_decision=True, trace=True):
    """Run construction in the current Rust session, leaving all incumbents intact."""
    metrics = defaultdict(int) if metrics is None else metrics
    trail = []
    rejected = 0
    since_decision = settings["decision_interval"] if first_decision else 0
    repair = False
    saw_repair = False
    last = None
    cutoff_reason = "deadline"
    while monotonic_ns() < cutoff:
        observation = menu(bridge, cutoff, repair, tick_limit)
        candidates = observation["candidates"]
        if not candidates:
            if allow_repair and not repair and observation["unassigned"] and observation["cutoff"] != "deadline":
                repair = True
                continue
            cutoff_reason = observation["cutoff"] or "no_proposal"
            break
        scored = None
        chosen_by = "rule"
        eager_repair = settings.get("repair_eager_model", True)
        eligible = since_decision >= settings["decision_interval"] or (repair and (eager_repair or not saw_repair))
        if len(candidates) > 1 and eligible:
            saw_repair |= repair
            if (policy is not None and
                    cutoff - monotonic_ns() >= settings["minimum_model_ms"] * 1_000_000):
                context = {**observation, "recent": last, "remaining_ns": max(0, cutoff - monotonic_ns()),
                           "phase": "repair" if repair else "construct"}
                scored = policy.choose(case, context, metrics)
                chosen_by = "qwen"
            if step_hook is not None and step_hook(observation, last, repair, scored):
                # Branch collection restores the routes and issues fresh IDs.
                observation = menu(bridge, cutoff, repair, tick_limit)
                candidates = observation["candidates"]
                if not candidates:
                    cutoff_reason = "no_proposal_after_restore"
                    break
                if scored is not None and len(scored) != len(candidates):
                    scored = None
                    chosen_by = "rule"
            since_decision = 0
        order = range(len(candidates)) if scored is None else sorted(range(len(scored)), key=lambda i: -scored[i])
        for i in order:
            candidate = candidates[i]
            last = execute(bridge, candidate, cutoff, tick_limit)
            last = {**last, "ns": monotonic_ns() - started}
            if trace:
                trail.append({**last, "candidate": candidate, "selector": chosen_by, "choice": i,
                              "menu": [c["id"] for c in candidates], "logits": scored,
                              "menu_complete": observation["complete"], "menu_cutoff": observation["cutoff"]})
            if last["status"] == "committed":
                since_decision += 1
                rejected = 0
                if last["deliverable"]:
                    return last, trail, "first_feasible"
                break
            if last["status"] == "cutoff":
                return last, trail, last["reason"]
            if last["status"] == "stale":
                raise RuntimeError("current joint menu was discarded")
            rejected += 1
        repair = allow_repair and (
            rejected >= settings["repair_after_rejections"] or
            (last and last["status"] == "committed" and 0 < last["unassigned"] <= 14)
        )
    return last, trail, cutoff_reason


def native(bridge, version, seed, cutoff, source, *, tuning=None):
    started = monotonic_ns()
    extra = {"tuning": tuning} if tuning is not None else {}
    result = bridge.call("native", version=version, seed=seed, start=source, deadline_ns=cutoff,
                         us=max(0, (cutoff - started) // 1000), **extra)
    return started, result


def outcomes(terminal, certified, native_entry, first_candidate, first_verified, started):
    if not terminal["deliverable"]:
        return first_candidate, first_verified
    if native_entry is not None:
        event = next((entry for entry in terminal["history"] if entry["deliverable"]), None)
        timing = terminal["native"]
        first_verified = (timing.get("verified_ns") or monotonic_ns()) - started
        if event and certified:
            first_candidate = (timing.get("started_ns") or native_entry) - started + 1000 * event["search_us"]
    return first_candidate, first_verified


def request(bridge, path, method, seed, limit_ms, cfg, model=None, *, tick_limit=None, trace=True):
    started = monotonic_ns()
    cpu_started = process_time_ns()
    worker_before = bridge.cpu_ns
    bridge.reset_timing()
    scene = read(path)
    frozen, version = scene["frozen_request"], scene["version"]
    deadline = started + limit_ms * 1_000_000
    settings = cfg["measurement"]
    search_cutoff = deadline - settings["reserve_ms"] * 1_000_000
    stage_cutoff = min(search_cutoff, started + int(limit_ms * 1_000_000 * settings["construction_fraction"]))
    metrics = defaultdict(int)
    static = bridge.call("load_frozen", request=frozen, version=version)
    metrics["request_decode_load_ns"] = monotonic_ns() - started
    terminal = last = first_candidate = first_verified = native_entry = None
    trail, stage, joint = [], None, {}
    tail = None
    policy = model if method == "L" else None
    if method not in ("N", "R", "L") or (method == "L" and policy is None):
        raise ValueError(f"invalid experiment arm {method}")
    if policy is not None:
        policy.reset_memory()
    if method != "N":
        bridge.call("joint_begin", seed=seed)
        if policy is not None:
            before = monotonic_ns()
            case = policy.prepare(frozen, static)
            metrics["request_static_features_ns"] = monotonic_ns() - before
        else:
            case = None
        last, trail, stage = construct(bridge, settings, stage_cutoff, started, metrics=metrics, policy=policy,
                                      case=case, trace=trace, tick_limit=tick_limit)
        if last is not None and last["deliverable"]:
            first_candidate = last["ns"]
            terminal = bridge.call("finish", version=version)
            first_verified = monotonic_ns() - started
            if not terminal["deliverable"]:
                raise RuntimeError("joint delivery differs from independent verification")
        joint = bridge.call("joint_stats")
        repair_fraction = settings.get("tail_fraction")
        if terminal is None and tick_limit is None and repair_fraction is not None:
            repair_cutoff = min(search_cutoff, started + int(limit_ms * 1_000_000 * repair_fraction))
            if monotonic_ns() < repair_cutoff:
                repair_entered = monotonic_ns()
                tail = bridge.call("repair_tail", version=version, seed=seed,
                                   rebuild=settings.get("tail_rebuild", True),
                                   capacity_first=settings.get("tail_capacity_first", False), **budget(repair_cutoff))
                tail["elapsed_ns"] = monotonic_ns() - repair_entered
                if last is not None and (tail["before"] != last["after"] or tail["unassigned_before"] != last["unassigned"]):
                    raise RuntimeError("tail repair received a different construction state")
                if tail["deliverable"]:
                    first_candidate = monotonic_ns() - started
                    terminal = bridge.call("finish", version=version)
                    first_verified = monotonic_ns() - started
                    if not terminal["deliverable"]:
                        raise RuntimeError("tail delivery differs from independent verification")
    if terminal is None and tick_limit is not None:
        terminal = bridge.call("finish", version=version)
        if terminal["deliverable"]:
            first_candidate = first_verified = monotonic_ns() - started
    if terminal is None:
        source = "original" if method == "N" else "working"
        native_entry, terminal = native(bridge, version, seed, search_cutoff, source)
        handoff = terminal["handoff"]
        expected = tail if tail is not None else last
        if expected is not None and (
            handoff["score"] != expected["after"] or handoff["unassigned"] != expected["unassigned"]
        ):
            raise RuntimeError("native received a different construction state")
        first_candidate, first_verified = outcomes(terminal, native_history_certifiable(frozen["problem"]),
                                                    native_entry, first_candidate, first_verified, started)
        if terminal["deliverable"] and first_verified is None:
            first_verified = monotonic_ns() - started
    if terminal["version"] != version or not terminal["oracle_ok"]:
        raise RuntimeError("independent verification or version check failed")
    # Account for writing the actual reply before the runner receives it.
    returned = monotonic_ns()
    wire = encoded(terminal)
    elapsed_ns = monotonic_ns() - started
    memory = policy.memory() if policy is not None else {}
    cpu_ns = process_time_ns() - cpu_started
    worker_cpu = None if worker_before is None or bridge.cpu_ns is None else bridge.cpu_ns - worker_before
    rpc = dict(bridge.timing)
    bridge.call("close")
    hard = hard_breakdown(frozen["problem"]["weights"], terminal["constraints"])
    return {"arm": method, "seed": seed, "budget_ms": limit_ms, "version": version,
            "delivered": terminal["deliverable"] and elapsed_ns <= limit_ms * 1_000_000,
            "timeout": elapsed_ns > limit_ms * 1_000_000, "first_candidate_ns": first_candidate,
            "first_verified_ns": first_verified, "elapsed_ns": elapsed_ns,
            "return_serialization_ns": elapsed_ns - (returned - started), "reply_bytes": len(wire),
            "native_entry_ns": None if native_entry is None else native_entry - started,
            "working_last": last, "phase_end": stage, "joint": joint, "metrics": dict(metrics), "rpc": rpc,
            "tail": tail,
            "cpu_ns": cpu_ns, "worker_cpu_ns": worker_cpu, "memory": memory, "trail": trail,
            "hard_other": hard, "terminal": terminal}


def hard_breakdown(weights, amounts):
    result = {}
    for name, amount in amounts.items():
        if name == "ticket_unassigned":
            continue
        first, *rest = name.split("_")
        proto = first + "".join(part.title() for part in rest)
        weight = int(weights.get(proto, {}).get("hard", 0))
        if amount and weight:
            result[name] = -weight * amount
    return result
