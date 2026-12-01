"""从可恢复状态分支，按 Rust 终局评分生成配对标签。"""

import random
from concurrent.futures import ProcessPoolExecutor
from time import monotonic_ns

from .bridge import Bridge
from .episode import Episode, counts_for, kind_insert
from .io import digest, read, write
from .scenes import order, permute

FOLLOWUP = "random-insert-remove-repair-v1"


def identity(action):
    if action["kind"] == "remove":
        return tuple(action["tasks"])
    return action["task"], action["agent"], action["at"]


def insertion_candidates(ep, preferred, rng):
    available = ep.available()
    priority = sorted(available, key=lambda t: (len(ep.static["candidates"][t]), ep.scene["tickets"][t]["window"][1]))
    exploration = available.copy()
    rng.shuffle(exploration)
    first = [preferred["task"]] if preferred else []
    tasks = list(dict.fromkeys(first + priority[:2] + exploration[:4]))
    menus = {str(t): ep.slots(t)["slots"] for t in tasks}
    usable = [t for t in tasks if menus[str(t)]]
    if not usable:
        return [], {"available": available, "slots": menus}
    anchor = usable[0]
    top, *rest = menus[str(anchor)]
    actions = []
    if preferred:
        actions.append(("collector", preferred))
    actions.append(("best_immediate", kind_insert(anchor, top)))
    if len(usable) > 1:
        t = usable[1]
        actions.append(("alternate_ticket", kind_insert(t, menus[str(t)][0])))
    alternate = next((slot for slot in rest if slot[0] != top[0]), None)
    if alternate is not None:
        actions.append(("alternate_resource", kind_insert(anchor, alternate)))
    else:
        alternate = rng.choice(rest) if rest else None
        if alternate is not None:
            actions.append(("alternate_position", kind_insert(anchor, alternate)))
    if rest:
        same_resource = [slot for slot in rest if slot[0] == top[0]]
        if same_resource:
            actions.append(("alternate_position", kind_insert(anchor, rng.choice(same_resource))))
    for t in usable[1:]:
        actions.append(("explore", kind_insert(t, rng.choice(menus[str(t)]))))
    return actions, {"available": available, "slots": menus}


def removal_candidates(ep, preferred, rng):
    movable = ep.movable()
    counts = counts_for(len(movable), ep.cfg["policy"]["remove_counts"])
    actions = [("collector", preferred)] if preferred else []
    for size in counts:
        actions.append(("random_count", {"kind": "remove", "tasks": sorted(rng.sample(movable, size))}))
    seed = rng.choice(movable)
    tickets = ep.scene["tickets"]
    matrix = ep.scene["matrices"][0]
    origin = tickets[seed]["location"]
    near = sorted(movable, key=lambda t: matrix["duration"][origin * matrix["n"] + tickets[t]["location"]])
    actions.insert(1, ("directed_related", {"kind": "remove", "tasks": sorted(near[:counts[len(counts) // 2]])}))
    return actions, {"movable": sorted(movable), "counts": counts}


def branch(ep, rng):
    settings = ep.cfg["sampling"]
    root = ep.snapshot()
    parent_contexts, parent_trace, parent_history = ep.context_refs, ep.trace, ep.history
    preferred, _, _ = ep.proposal()
    cache = ep.cache
    ep.restore(root, cache)
    ep.limit = ep.ticks + settings["branch_ticks"]
    build = removal_candidates if ep.phase == "remove" else insertion_candidates
    proposals, menus = build(ep, preferred, rng)
    unique = {}
    for source, action in proposals:
        unique.setdefault(identity(action), (source, action))
    choices = list(unique.values())[:settings["candidates"]]
    results = []
    paired_seed = rng.getrandbits(63)
    target_round = min(root["round"] + 2, root["round_limit"])
    try:
        if len(choices) < 2:
            return None
        ep.trace = None
        for source, action in choices:
            started = monotonic_ns()
            ep.restore(root)
            ep.context_refs = {}
            ep.history = []
            ep.roles, ep.rule = (False, False), "random"
            ep.rng.seed(paired_seed)
            ep.reset_order()
            ep.limit, ep.round_limit = ep.ticks + settings["branch_ticks"], target_round
            feedback, _ = ep.step(action)
            if feedback["status"] != "committed":
                raise RuntimeError(f"branch action did not commit: {feedback}")
            outcome = ep.run()
            results.append({"source": source, "action": action, "feedback": feedback,
                            "terminal": outcome["terminal"], "initial": outcome["initial"],
                            "cost_ns": monotonic_ns() - started, "ticks": ep.ticks - root["engine"]["ticks"],
                            "rounds": outcome["rounds"], "termination": outcome["termination"]})
        ranks = ep.bridge.call("rank", scores=[row["terminal"]["score"] for row in results])
        return {"root": root, "menus": menus, "alternatives": results, "ranks": ranks,
                "rollout": {"policy": FOLLOWUP, "seed": paired_seed, "ticks": settings["branch_ticks"],
                            "end_round": target_round}}
    finally:
        ep.context_refs, ep.trace, ep.history = parent_contexts, parent_trace, parent_history
        ep.restore(root, cache)


def collect_one(run, cfg, row, edition, collector, policy=None):
    path = run / "labels" / edition / f"{row['key']}.json.gz"
    if path.exists():
        saved = read(path)
        if (saved["collector"], saved["scene_sha"], saved["edition"]) != (collector, row["sha256"], edition):
            raise ValueError(f"label lineage mismatch: {path}")
        return saved["summary"]
    before = monotonic_ns()
    original = read(run / row["file"])
    if digest(original) != row["sha256"]:
        raise ValueError("scene hash mismatch")
    salt = {"initial": 19, "self1": 37, "self2": 53}[edition]
    rng = random.Random(row["seed"] + salt)
    mapping = order(original, rng)
    scene = permute(original, mapping)
    seed = rng.getrandbits(63)
    rule = ("random", "scarce", "due")[(row["seed"] // 1009) % 3]
    groups = []
    nt = len(scene["tickets"])
    targets = {nt // 6, nt // 2}

    def sample(ep):
        if len(groups) >= cfg["sampling"]["checkpoints"]:
            return
        late_round = cfg["policy"]["refresh_rounds"]
        checkpoint = ((ep.phase == "construct" and ep.phase_moves in targets)
                      or (ep.phase in ("remove", "repair") and ep.round in (0, late_round) and ep.phase_moves == 0))
        if checkpoint:
            group = branch(ep, rng)
            if group is not None:
                groups.append(group)

    with Bridge() as bridge:
        ep = Episode(bridge, scene, cfg, seed, "A" if policy is None else "D", policy, rule=rule)
        result = ep.run(sample)
        summary = {"group": row["key"], "elapsed_ns": monotonic_ns() - before, "labels": len(groups),
                   "non_ties": sum(len(set(g["ranks"])) > 1 for g in groups),
                   "by_phase": {phase: sum(g["root"]["phase"] == phase for g in groups) for phase in ("construct", "remove", "repair")},
                   "score": result["terminal"]["score"], "deliverable": result["terminal"]["deliverable"],
                   "parent_rounds": result["rounds"], "actions": len(ep.trace)}
        write(path, {"group": row["key"], "edition": edition, "collector": collector, "scene_sha": row["sha256"],
                     "source_file": row["file"], "permutation": mapping, "static": ep.static, "seed": seed, "rule": rule,
                     "groups": groups, "scope": "frozen_snapshot", "result": result, "contexts": ep.context_refs,
                     "trace": ep.trace, "summary": summary})
        return summary


def collect(run, cfg, edition, collector, policy=None, jobs=1):
    rows = read(run / "split.json")["groups"]["train"]
    summary_path = run / "labels" / edition / "summary.json"
    if summary_path.exists():
        summary = read(summary_path)
        if summary["collector"] != collector or summary["instances"] != len(rows):
            raise ValueError("collection summary lineage mismatch")
        if all((summary_path.parent / f"{r['key']}.json.gz").exists() for r in rows):
            return summary
    start = monotonic_ns()
    if policy is None and jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(collect_one, run, cfg, row, edition, collector) for row in rows]
            results = [future.result() for future in futures]
    else:
        results = []
        for i, row in enumerate(rows, 1):
            results.append(collect_one(run, cfg, row, edition, collector, policy))
            if i == 1 or i % 8 == 0 or i == len(rows):
                print(f"collect {edition}: {i}/{len(rows)} instances", flush=True)
    totals = {"wall_s": (monotonic_ns() - start) / 1e9, "instance_s": sum(row["elapsed_ns"] for row in results) / 1e9,
              "instances": len(results), "labels": sum(row["labels"] for row in results),
              "non_ties": sum(row["non_ties"] for row in results), "deliverable": sum(row["deliverable"] for row in results),
              "by_phase": {phase: sum(row["by_phase"][phase] for row in results) for phase in ("construct", "remove", "repair")}}
    write(summary_path, {**totals, "rows": results, "collector": collector, "followup": FOLLOWUP})
    print(f"collect {edition}: {totals}", flush=True)
    return totals


def dependency_identity(candidate):
    from .episode import as_tuple

    return tuple(as_tuple(candidate[field]) for field in ("kind", "anchor", "tasks", "resources", "variant", "displaced"))


def dependency_rank(rows):
    # Timing at millisecond resolution avoids labelling IPC jitter as a
    # different scheduling outcome. Failures share the primary label.
    def rank(row):
        if not row["delivered"]:
            return (0,)
        return 1, -(row["first_candidate_ns"] // 2_000_000), *row["score"]

    values = [rank(row) for row in rows]
    order = {key: i for i, key in enumerate(sorted(set(values), reverse=True))}
    return [order[key] for key in values]


def dependency_branch(bridge, version, cfg, state, root, choices, seed, horizon_ms):
    from . import dependency as dep

    settings = {**cfg["measurement"], "construction_fraction": cfg["sampling"]["construction_fraction"]}
    release_identities = [dependency_identity(state["candidates"][i]) for i in choices]
    rows = []
    for identity in release_identities:
        bridge.call("restore", state=root)
        started = monotonic_ns()
        deadline = started + horizon_ms * 1_000_000
        native_cutoff = deadline - 12_000_000
        stage_cutoff = min(native_cutoff, started + int(horizon_ms * 1_000_000 * settings["construction_fraction"]))
        observation = dep.menu(bridge, stage_cutoff, state["phase"] == "repair")
        candidate = next((c for c in observation["candidates"] if dependency_identity(c) == identity), None)
        if candidate is None:
            raise RuntimeError("counterfactual did not restore a comparable joint menu")
        head = dep.execute(bridge, candidate, stage_cutoff)
        last = head
        first = verified = None
        if not head["deliverable"]:
            after, _, _ = dep.construct(bridge, settings, stage_cutoff, started, first_decision=False, trace=False)
            last = after or head
        if last["deliverable"]:
            first = last.get("ns", monotonic_ns() - started)
            terminal = bridge.call("finish", version=version)
            verified = monotonic_ns() - started
        else:
            entry, terminal = dep.native(bridge, version, seed, native_cutoff, "working")
            first, verified = dep.outcomes(terminal, True, entry, first, verified, started)
        encoded = dep.encoded(terminal)
        elapsed = monotonic_ns() - started
        delivered = terminal["deliverable"] and elapsed <= deadline - started
        rows.append({"action": candidate, "feedback": head, "delivered": delivered,
                     "first_candidate_ns": (first if first is not None else verified) if terminal["deliverable"] else None,
                     "first_verified_ns": verified, "score": terminal["score"], "unassigned": terminal["unassigned"],
                     "violations": dep.hard_breakdown(state["weights"], terminal["constraints"]),
                     "cost_ns": elapsed, "ticks": last["ticks"] - root["ticks"], "reply_bytes": len(encoded),
                     "native": terminal.get("native")})
    bridge.call("restore", state=root)
    return rows


def collect_dependency(run, cfg, edition, collector, *, policy=None, sizes=None):
    from collections import defaultdict

    from . import dependency as dep
    from .dependency_scenes import permute_frozen

    settings = cfg["sampling"]
    rows = read(run / "split.json")["groups"]["train"]
    rows = [row for row in rows if sizes is None or row["batches"] in sizes]
    history = []
    lineage = {"action": dep.ACTIONS, "feature": dep.FEATURES, "followup": dep.FOLLOWUP,
               "collector": collector, "sampling": digest(settings)}
    for row in rows:
        output = run / "labels" / edition / f"{row['key']}.json.gz"
        if output.exists():
            label = read(output)
            if label["lineage"] != lineage or label["source_version"] != row["version"]:
                raise ValueError("incompatible saved dependency labels")
            history.append(label["summary"])
            continue
        started = monotonic_ns()
        original = read(run / row["file"])
        if digest(original["frozen_request"]) != row["version"]:
            raise ValueError("train request changed")
        mapping_seed = int(digest([row["seed"], edition, "permutation"])[:16], 16)
        rng = random.Random(mapping_seed)
        scene, _ = permute_frozen(original, random.Random(mapping_seed))
        frozen, version = scene["frozen_request"], scene["version"]
        nt = len(frozen["problem"]["tickets"])
        trajectory_seed = rng.getrandbits(63)
        captures = {}
        samples = []
        metrics = defaultdict(int)
        all_committed = 0
        with Bridge() as bridge:
            static = bridge.call("load_frozen", request=frozen, version=version)
            bridge.call("joint_begin", seed=trajectory_seed)
            case = None if policy is None else policy.prepare(frozen, static)
            parent_start = monotonic_ns()
            parent_cutoff = parent_start + 2_000_000_000
            def capture(view, recent, repair, scores):
                remaining = view["unassigned"] / nt
                phase = "repair" if repair else "construct"
                # Capture empty, middle and tail. Distinct repair slots require
                # a move recipe in the actual shared candidate menu.
                is_repair = any(c["kind"] == "repair" for c in view["candidates"])
                bucket = ("repair", int(remaining > .18)) if repair and is_repair else (
                    "construct", sum(remaining <= mark for mark in (.90, .68, .40, .15)))
                if bucket not in captures and len(captures) < settings["states_per_root"] + 1:
                    horizon = settings["rollout_ms"][(len(captures) + row["seed"]) % len(settings["rollout_ms"])]
                    if row["batches"] == 120 and remaining > .32:
                        horizon = 2000
                    value = {**view, "recent": recent, "remaining_ns": int(horizon * 1e6 * settings["construction_fraction"]),
                             "phase": phase, "weights": frozen["problem"]["weights"]}
                    captures[bucket] = (value, bridge.call("snapshot"), horizon, scores)
            _, trail, stage = dep.construct(bridge, cfg["measurement"], parent_cutoff, parent_start,
                                           policy=policy, case=case, metrics=metrics, step_hook=capture)
            all_committed = sum(t["status"] == "committed" for t in trail)
            for value, snapshot, horizon, scores in captures.values():
                menu = value["candidates"]
                wanted = [0]
                if scores is not None:
                    wanted.append(max(range(len(scores)), key=scores.__getitem__))
                repair = next((i for i, c in enumerate(menu) if c["kind"] == "repair"), None)
                if repair is not None:
                    wanted.append(repair)
                other = list(range(len(menu)))
                rng.shuffle(other)
                choices = list(dict.fromkeys([*wanted, *other]))[:settings["comparison_candidates"]]
                if len(choices) < 2:
                    continue
                paired_seed = rng.getrandbits(63)
                outcomes = dependency_branch(bridge, version, cfg, value, snapshot, choices, paired_seed, horizon)
                observation = {k: v for k, v in value.items() if k != "weights"}
                observation["candidates"] = [menu[i] for i in choices]
                samples.append({"state": observation, "snapshot": snapshot, "choices": choices,
                                "alternatives": outcomes, "ranks": dependency_rank(outcomes),
                                "rollout": {"policy": dep.FOLLOWUP, "seed": paired_seed, "budget_ms": horizon}})
            bridge.call("close")
        summary = {"group": row["key"], "batches": row["batches"], "labels": len(samples),
                   "primary_non_ties": sum(len(set(s["ranks"])) > 1 for s in samples),
                   "branches": sum(len(s["alternatives"]) for s in samples),
                   "delivered_branches": sum(a["delivered"] for s in samples for a in s["alternatives"]),
                   "by_phase": {p: sum(s["state"]["phase"] == p for s in samples) for p in dep.PHASES},
                   "repair_branches": sum(a["action"]["kind"] == "repair" for s in samples for a in s["alternatives"]),
                   "committed_repair_branches": sum(a["action"]["kind"] == "repair" and a["feedback"]["status"] == "committed"
                                                    for s in samples for a in s["alternatives"]),
                   "parent_committed": all_committed, "parent_qwen_calls": metrics["head_calls"], "parent_end": stage,
                   "elapsed_ns": monotonic_ns() - started}
        write(output, {"lineage": lineage, "source_file": row["file"], "source_version": row["version"],
                       "version": version, "mapping_seed": mapping_seed, "static": static, "groups": samples,
                       "trajectory_seed": trajectory_seed, "summary": summary})
        history.append(summary)
        print(f"{edition} {row['key']}: {summary['labels']} states, {summary['primary_non_ties']} primary differences",
              flush=True)
    write(run / "labels" / edition / "summary.json", {"lineage": lineage, "rows": history})
    return history


def collect_dependency_focus(run, cfg, collector):
    """Controlled training rollouts with a few cold stops removed from a certified shift."""
    from . import dependency as dep
    from .dependency_scenes import permute_frozen

    settings = cfg["sampling"]
    lineage = {"action": dep.ACTIONS, "feature": dep.FEATURES, "followup": dep.FOLLOWUP,
               "collector": collector, "sampling": digest(settings), "source": "training-certificate-rollback-v1"}
    summaries = []
    for row in read(run / "split.json")["groups"]["train"]:
        if row["batches"] < 64:
            continue
        path = run / "labels/focus" / f"{row['key']}.json.gz"
        if path.exists():
            saved = read(path)
            if saved["lineage"] != lineage or saved["source_version"] != row["version"]:
                raise ValueError("focused repair label lineage differs")
            summaries.append(saved["summary"])
            continue
        original = read(run / row["file"])
        certificate = read(run / "certificates" / f"{row['key']}.json.gz")
        if digest(certificate) != row["certificate_sha256"] or certificate["version"] != row["version"]:
            raise ValueError("training certificate differs from the split")
        mapping_seed = int(digest([row["seed"], "focus"])[:16], 16)
        rng = random.Random(mapping_seed)
        source_routes = certificate["witnesses"][0]["routes"]
        original["frozen_request"]["initialSolution"] = {
            "routes": [{"agent": a, "tickets": route} for a, route in enumerate(source_routes)]}
        remapped, _ = permute_frozen(original, random.Random(mapping_seed))
        frozen = remapped["frozen_request"]
        witness = frozen.pop("initialSolution")["routes"]
        version = digest(frozen)
        related = {}
        for edge in frozen["problem"]["relatedPairs"]:
            related.setdefault(edge["first"], []).append(edge["second"])
        groups = list(related)
        rng.shuffle(groups)
        samples = []
        started = monotonic_ns()
        with Bridge() as bridge:
            for it in range(settings["focused_repair_states"]):
                anchors = groups[2 * it:2 * it + 2]
                removed = {t for anchor in anchors for t in related[anchor][1:]}
                partial = {"routes": [{"agent": r["agent"], "tickets": [t for t in r["tickets"] if t not in removed]}
                                      for r in witness]}
                request = {**frozen, "initialSolution": partial}
                rollout_version = digest(request)
                static = bridge.call("load_frozen", version=rollout_version, request=request)
                root_check = bridge.call("finish", version=rollout_version)
                if root_check["unassigned"] != len(removed) or dep.hard_breakdown(
                    frozen["problem"]["weights"], root_check["constraints"]
                ):
                    raise RuntimeError("controlled rollback added a conflict before sampling")
                bridge.call("joint_begin", seed=rng.getrandbits(63))
                state = dep.menu(bridge, monotonic_ns() + 1_000_000_000, repair=True)
                horizon = cfg["budgets_ms"][it % len(cfg["budgets_ms"])]
                if len(state["candidates"]) >= 2:
                    candidates = state["candidates"]
                    repair = next((j for j, c in enumerate(candidates) if c["kind"] == "repair"), 0)
                    ordinary = next((j for j, c in enumerate(candidates) if c["kind"] == "joint"), 0)
                    other = list(range(len(candidates)))
                    rng.shuffle(other)
                    choices = list(dict.fromkeys([repair, ordinary, *other]))[:settings["comparison_candidates"]]
                    state.update(recent=None, phase="repair", weights=frozen["problem"]["weights"],
                                 remaining_ns=int(horizon * 1e6 * settings["construction_fraction"]))
                    snapshot = bridge.call("snapshot")
                    seed = rng.getrandbits(63)
                    outcomes = dependency_branch(bridge, rollout_version, cfg, state, snapshot, choices, seed, horizon)
                    state.pop("weights")
                    state["candidates"] = [candidates[i] for i in choices]
                    samples.append({"state": state, "snapshot": snapshot, "choices": choices,
                                    "alternatives": outcomes, "ranks": dependency_rank(outcomes),
                                    "rollout": {"policy": dep.FOLLOWUP, "seed": seed, "budget_ms": horizon,
                                                "version": rollout_version}})
                bridge.call("close")
        summary = {"group": row["key"], "labels": len(samples),
                   "primary_non_ties": sum(len(set(s["ranks"])) > 1 for s in samples),
                   "branches": sum(len(s["alternatives"]) for s in samples),
                   "delivered_branches": sum(a["delivered"] for s in samples for a in s["alternatives"]),
                   "committed_repair_branches": sum(a["action"]["kind"] == "repair" and a["feedback"]["status"] == "committed"
                                                    for s in samples for a in s["alternatives"]),
                   "elapsed_ns": monotonic_ns() - started}
        write(path, {"lineage": lineage, "source_file": row["file"], "source_version": row["version"], "version": version,
                     "mapping_seed": mapping_seed, "static": static, "groups": samples, "summary": summary})
        summaries.append(summary)
        print(f"focus {row['key']}: {summary['labels']} states, {summary['primary_non_ties']} primary differences", flush=True)
    write(run / "labels/focus/summary.json", {"lineage": lineage, "rows": summaries})
    return summaries
