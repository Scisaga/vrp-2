"""The shared tail menu, exact work accounting and complete request clock."""

from collections import Counter, defaultdict
from time import monotonic_ns, process_time_ns

from . import dependency as dep
from .io import digest, encoded, read

ACTIONS = "cold-three-car-tail-v1"
FEATURES = "local-tail-relations-v1"
LABELS = "first-verified-tail-rollout-v1"
CONTINUATION = "margin"


def stamp(menu):
    return {k: menu[k] for k in ("request_id", "revision", "serial")}


def candidate_hash(menu):
    return digest(menu["candidates"])


def state_hash(snapshot):
    joint = snapshot.get("joint") or {}
    return digest([snapshot[k] for k in ("version", "current", "best", "deliverable", "ticks")]
                  + [joint.get("seed"), joint.get("failed")])


def menu_for(bridge, version, cutoff, settings):
    limits = dep.budget(cutoff)
    return bridge.call("tail_menu", version=version, max=settings["menu"],
                       us=limits["us"], deadline_ns=limits["deadline_ns"])


def context_for(bridge, version, menu, cutoff, recent=None):
    context = bridge.call("tail_context", version=version, **stamp(menu))
    return {**menu, **context, "remaining_ns": max(0, cutoff - monotonic_ns()), "recent": recent or {}}


def rule_order(menu, rule):
    def rank(c):
        if rule == "slack":
            return (c["scarcity"], c["slack"], len(c["moves"]), c["approach"], -c["spare"], c["id"])
        if rule == "margin":
            return (len(c["moves"]), -c["spare"], c["approach"], c["scarcity"], c["id"])
        if rule == "short":
            return (len(c["moves"]), c["approach"], c["scarcity"], -c["spare"], c["id"])
        if rule == "enum":
            return (c["id"],)
        raise ValueError(f"unknown tail rule {rule}")

    return [c["id"] for c in sorted(menu["candidates"], key=rank)]


def model_order(menu, scores):
    if len(scores) != len(menu["candidates"]):
        raise RuntimeError("tail head did not score the whole menu")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def execute(bridge, version, menu, order, cutoff, work, *, reorder_preparation=False):
    extra = {"reorder_preparation": True} if reorder_preparation else {}
    result = bridge.call("tail_execute", version=version, **stamp(menu), order=order, **extra,
                         **dep.budget(cutoff, work))
    if result["status"] == "stale":
        raise RuntimeError("used an expired tail candidate menu")
    if result["work"] > work or result["work"] != result["route_trials"] + result["full_trials"]:
        raise RuntimeError("exact tail work counter exceeded its quota")
    return result


def prepare(bridge, path, seed, budget_ms, cfg, started, *, save=False):
    settings = cfg["measurement"]
    scene = read(path)
    version = scene["version"]
    deadline = started + budget_ms * 1_000_000
    native_cutoff = deadline - settings["reserve_ms"] * 1_000_000
    construction = min(native_cutoff, started + int(budget_ms * 1_000_000 * settings["construction_fraction"]))
    tail = min(native_cutoff, started + int(budget_ms * 1_000_000 * settings["tail_fraction"]))
    bridge.call("load_frozen", version=version, request=scene["frozen_request"])
    loaded = monotonic_ns()
    bridge.call("joint_begin", seed=seed)
    last, _, stop = dep.construct(bridge, settings, construction, started, trace=False,
                                  tick_limit=settings["construction_trials"])
    constructed = monotonic_ns()
    common = None
    if not (last and last["deliverable"]) and monotonic_ns() < tail:
        repair_cutoff = min(tail, monotonic_ns() + settings["common_repair_ms"] * 1_000_000)
        common = bridge.call("repair_tail", version=version, seed=seed, rebuild=True, **dep.budget(repair_cutoff))
    repaired = monotonic_ns()
    snapshot = bridge.call("snapshot")
    digest_state = state_hash(snapshot)
    delivered = bool(snapshot["deliverable"])
    return {"scene": scene, "version": version, "deadline": deadline, "tail_cutoff": tail,
            "native_cutoff": native_cutoff, "construction_stop": stop,
            "entry_hash": digest_state, "common": common, "delivered": delivered,
            "timing": {"decode_load_ns": loaded - started, "construction_ns": constructed - loaded,
                       "common_ns": repaired - constructed, "snapshot_ns": monotonic_ns() - repaired},
            "initial": snapshot if save else None}


def run_tail(bridge, version, cutoff, settings, rule, *, model=None, metrics=None, first=None,
             work=None, rounds=None, observer=None, record_order=True, reorder_preparation=False):
    """Rank the first informative menu with the model, then use the shared rule."""
    metrics = defaultdict(int) if metrics is None else metrics
    limit = settings["work"] if work is None else work
    max_rounds = settings["rounds"] if rounds is None else rounds
    spent = 0
    recent = {}
    histories = []
    options = None
    last = None
    model_used = False
    for step in range(max_rounds):
        if monotonic_ns() >= cutoff or spent >= limit:
            break
        before = monotonic_ns()
        options = menu_for(bridge, version, cutoff, settings)
        metrics["menu_ns"] += monotonic_ns() - before
        candidates = options["candidates"]
        if not candidates:
            histories.append({"coverage": options["coverage"], "pool": candidate_hash(options), "trials": []})
            break
        rule_ids = rule_order(options, rule if step == 0 else CONTINUATION)
        scores = None
        if step == 0 and first is not None:
            order = [first]
            selector = "forced"
        elif (model is not None and not model_used and len(rule_ids) > 1
              and cutoff - monotonic_ns() >= settings["minimum_model_ms"] * 1_000_000):
            before = monotonic_ns()
            context = context_for(bridge, version, options, cutoff, recent)
            metrics["context_ns"] += monotonic_ns() - before
            scores = model.choose(context, metrics)
            order = model_order(options, scores)
            model_used = True
            selector = "qwen"
        else:
            order, selector = rule_ids, "rule"
        if observer is not None and observer(options, order, selector, scores, recent):
            # Counterfactual branches restore the working state and invalidate
            # request-local candidate IDs. Membership and order must match.
            refreshed = menu_for(bridge, version, cutoff, settings)
            if candidate_hash(refreshed) != candidate_hash(options):
                raise RuntimeError("tail menu membership changed after restoring a branch")
            options = refreshed
        last = execute(bridge, version, options, order, cutoff, limit - spent,
                       reorder_preparation=reorder_preparation)
        spent += last["work"]
        timings = last["trials"]
        metrics["exact_ns"] += sum(t["ns"] for t in timings)
        metrics["route_trials"] += last["route_trials"]
        metrics["full_trials"] += last["full_trials"]
        metrics["route_nodes"] += sum(t["nodes"] for t in timings)
        metrics["menus"] += 1
        recent = {"tried": len(timings), "work": last["work"], "status": last["status"],
                  "failure": dict(Counter(t["status"] for t in timings)), "score": last["score"]}
        history = {"pool": candidate_hash(options), "coverage": options["coverage"], "selector": selector,
                   "candidates": len(candidates), "trials": timings, "unassigned": last["unassigned"],
                   "deliverable": last["deliverable"], "work": last["work"], "stop": last["stop"]}
        if record_order:
            history.update(order=order, rule=rule_ids, logits=scores,
                           first_choice=candidates[order[0]] if order else None)
        histories.append(history)
        if last["status"] != "committed" or last["deliverable"]:
            break
    return {"work": spent, "trail": histories, "last": last, "model_used": model_used}


def request(bridge, path, seed, budget_ms, cfg, rule, *, model=None):
    started = monotonic_ns()
    cpu_started = process_time_ns()
    worker_before = bridge.cpu_ns
    bridge.reset_timing()
    if model is not None:
        model.reset_memory()
    forced = prepare(bridge, path, seed, budget_ms, cfg, started)
    entry_ns = monotonic_ns() - started
    version, deadline = forced["version"], forced["deadline"]
    metrics = defaultdict(int)
    metrics.update(forced["timing"])
    terminal = tail = first = None
    if not forced["delivered"]:
        tail = run_tail(bridge, version, forced["tail_cutoff"], cfg["measurement"], rule, model=model, metrics=metrics)
    if forced["delivered"] or (tail and tail["last"] and tail["last"]["deliverable"]):
        terminal = bridge.call("finish", version=version)
        if not terminal["deliverable"]:
            raise RuntimeError("tail commit differs from independent verification")
        first = monotonic_ns() - started
    if terminal is None:
        native_entry, terminal = dep.native(bridge, version, seed, forced["native_cutoff"], "working")
        _, first = dep.outcomes(terminal, dep.native_history_certifiable(forced["scene"]["frozen_request"]["problem"]),
                                native_entry, None, None, started)
        if terminal["deliverable"] and first is None:
            first = monotonic_ns() - started
    if terminal["version"] != version or not terminal["oracle_ok"]:
        raise RuntimeError("tail result did not pass version or independent verification")
    returned = monotonic_ns()
    wire = encoded(terminal)
    elapsed = monotonic_ns() - started
    memory = model.memory() if model is not None else {}
    cpu_ns = process_time_ns() - cpu_started
    worker_ns = None if worker_before is None or bridge.cpu_ns is None else bridge.cpu_ns - worker_before
    bridge.call("close")
    return {"budget_ms": budget_ms, "seed": seed, "version": version,
            "delivered": terminal["deliverable"] and started + elapsed <= deadline,
            "timeout": started + elapsed > deadline, "first_verified_ns": first,
            "elapsed_ns": elapsed, "serialization_ns": elapsed - (returned - started), "reply_bytes": len(wire),
            "entry_ns": entry_ns, "entry_hash": forced["entry_hash"], "common": forced["common"],
            "construction_stop": forced["construction_stop"], "metrics": dict(metrics), "rpc": dict(bridge.timing),
            "cpu_ns": cpu_ns, "worker_cpu_ns": worker_ns, "memory": memory, "tail": tail,
            "hard_other": dep.hard_breakdown(forced["scene"]["frozen_request"]["problem"]["weights"],
                                            terminal["constraints"]), "terminal": terminal}
