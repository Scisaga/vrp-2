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
            ep.blocked.update(root["blocked"])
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
