"""Replay frozen cold-chain seeds and compare the quality reached by one solver."""

import argparse
import csv
import hashlib
import os
from collections import Counter
from pathlib import Path
from time import monotonic_ns

from vrp2.bridge import Bridge
from vrp2.io import ROOT, digest, encoded, files_digest, provenance, read, write


CONFIG = ROOT / "configs/dependency-whole-shift.json"
ARMS = ("R", "Q")
SEARCH_MS = (250, 1000, 2000)
TARGET_BUDGET_MS = 2000
REFERENCE_BUDGET_MS = 5000


def archive(reference, group, seed, cutoff, freeze):
    rows = {}
    for arm in ARMS:
        key = group["key"]
        row = read(reference / "test/rows" / f"{key}-{cutoff}-{seed}-{arm}.json.gz")
        if (row["root"], row["arm"], row["seed"], row["budget_ms"], row["version"], row["signature"]) != (
                key, arm, seed, cutoff, group["version"], freeze):
            raise ValueError(f"{key}: paired trace differs from the frozen manifest")
        if not row["initial"]["oracle_ok"] or not row["terminal"]["oracle_ok"]:
            raise ValueError(f"{key}: archived plan failed independent scoring")
        rows[arm] = row
    return rows


def archived_quality(pairs):
    feasible_maps = Counter()
    all_grades = Counter()
    feasible_grades = Counter()
    equal_handoffs = 0
    for pair in pairs:
        r, q = (pair[a] for a in ARMS)
        if r["timeout"] or q["timeout"]:
            all_grades["timeout"] += 1
        else:
            a, b = r["terminal"]["score"], q["terminal"]["score"]
            all_grades["Q" if b > a else "R" if a > b else "tie"] += 1
        feasible_maps["both" if r["delivered"] and q["delivered"] else
                      "only_R" if r["delivered"] else "only_Q" if q["delivered"] else "neither"] += 1
        if r["delivered"] and q["delivered"]:
            a, b = r["terminal"]["score"], q["terminal"]["score"]
            feasible_grades["Q" if b > a else "R" if a > b else "tie"] += 1
            equal_handoffs += r["terminal"]["handoff"]["routes"] == q["terminal"]["handoff"]["routes"]
    return {"pairs": len(pairs), "delivery": dict(feasible_maps), "all_grades": dict(all_grades),
            "feasible_grades": dict(feasible_grades), "equal_jointly_delivered_handoffs": equal_handoffs}


def quality_target(short, long):
    """Reference score is the other run's verified rule endpoint, above either handoff."""
    rule = short["R"]
    if not rule["delivered"]:
        return None
    target = rule["terminal"]["score"]
    if any(row["terminal"]["handoff"]["score"] >= target for row in long.values()):
        return None
    result = {"root": rule["root"], "seed": rule["seed"], "score": target, "arms": {}}
    histories = {}
    for arm, row in long.items():
        terminal = row["terminal"]
        histories[arm] = [point["score"] for point in terminal["history"]]
        hit = next((point for point in terminal["history"]
                    if point["deliverable"] and point["score"] >= target), None)
        result["arms"][arm] = {
            "native_hit_us": hit["search_us"] if hit else None,
            "native_observed_us": terminal["native"]["engine_us"],
            "verified_endpoint_reaches_target": row["delivered"] and terminal["score"] >= target,
            "initial_ns": row["initial_ns"],
        }
    result["same_native_handoff"] = long["R"]["terminal"]["handoff"] == long["Q"]["terminal"]["handoff"]
    result["same_native_score_sequence"] = histories["R"] == histories["Q"]
    return result


def replay(bridge, scene, row, cutoff, run, signature):
    path = run / "rows" / f"{row['root']}-{row['seed']}-{cutoff}-{row['arm']}.json.gz"
    if path.exists():
        saved = read(path)
        if saved["signature"] != signature:
            raise ValueError(f"replay signature changed for {path.name}; use a new run directory")
        return saved
    version = row["version"]
    start = row["initial"]
    request = {**scene["frozen_request"], "initialSolution": {
        "routes": [{"agent": agent, "tickets": route} for agent, route in enumerate(start["routes"]) if route],
    }}
    bridge.call("load_frozen", version=version, request=request)
    proof = bridge.call("verify", version=version, routes=start["routes"], score=start["score"])
    for key in ("version", "oracle_ok", "physical_ok", "deliverable", "unassigned", "score", "routes"):
        if proof[key] != start[key]:
            raise RuntimeError(f"{path.name}: starting plan changed under replay")
    try:
        started = monotonic_ns()
        terminal = bridge.call("native", version=version, seed=row["seed"], start="original", us=cutoff * 1000)
        encoded(terminal)
        elapsed = monotonic_ns() - started
    finally:
        bridge.call("close")
    handoff = terminal["handoff"]
    for key in ("score", "unassigned", "routes"):
        if handoff[key] != start[key]:
            raise RuntimeError(f"{path.name}: search received a different starting plan")
    native = terminal["native"]
    if (terminal["version"] != version or not terminal["oracle_ok"] or
            native["strategy"] != "Candidate" or native["threads"] != 1):
        raise RuntimeError(f"{path.name}: replay uses an unverified plan or different solver")
    result = {"signature": signature, "root": row["root"], "seed": row["seed"], "arm": row["arm"],
              "search_limit_ms": cutoff, "replay_ns": elapsed, "original_initial_ns": row["initial_ns"],
              "start_digest": digest(start["routes"]), "terminal": terminal}
    write(path, result)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    args = cli.parse_args()
    reference, run = args.reference, args.run
    cfg = read(CONFIG)
    frozen, split = (read(reference / name) for name in ("frozen.json", "split.json"))
    if frozen["split"] != digest(split) or frozen["config"] != digest(cfg):
        raise ValueError("reference scenario split or configuration changed")
    source = provenance(frozen["source"]["engine_revision"])
    if source["engine_hash"] != frozen["source"]["engine_hash"]:
        raise ValueError("local vrp-1 search source differs from the frozen experiment")
    freeze = digest(frozen)
    bridge_exe = ROOT / "bridge/target/release" / ("vrp2-bridge.exe" if os.name == "nt" else "vrp2-bridge")
    metadata = {"freeze": freeze, "checkpoint": frozen["checkpoint"], "search_ms": SEARCH_MS,
                "seeds": cfg["seeds"], "engine_revision": source["engine_revision"],
                "engine_hash": source["engine_hash"], "code_hash": source["code_hash"],
                "runner_hash": files_digest(ROOT, [Path(__file__).resolve()]),
                "bridge_sha256": hashlib.sha256(bridge_exe.read_bytes()).hexdigest()}
    signature = digest(metadata)
    run.mkdir(parents=True, exist_ok=True)
    archived = {cutoff: [] for cutoff in cfg["budgets_ms"]}
    reused_start = Counter()
    targets, results = [], []
    with Bridge() as bridge:
        for i, group in enumerate(split["groups"]["test"]):
            scene = read(reference / group["file"])
            if scene["version"] != group["version"] or scene["frozen_request"].get("initialSolution"):
                raise ValueError(f"{group['key']}: expected the original frozen empty request")
            for j, seed in enumerate(cfg["seeds"]):
                for cutoff, rows in archived.items():
                    rows.append(archive(reference, group, seed, cutoff, freeze))
                short = archived[TARGET_BUDGET_MS][-1]
                long = archived[REFERENCE_BUDGET_MS][-1]
                target = quality_target(short, long)
                if target is not None:
                    targets.append(target)
                for arm in ARMS:
                    reused_start[arm] += short[arm]["initial"]["routes"] == long[arm]["initial"]["routes"]
                reused_start["between_arms"] += long["R"]["initial"]["routes"] == long["Q"]["initial"]["routes"]
                for k, cutoff in enumerate(SEARCH_MS):
                    order = ARMS if (i + j + k) % 2 == 0 else ARMS[::-1]
                    pair = {arm: replay(bridge, scene, long[arm], cutoff, run, signature) for arm in order}
                    results.extend(pair.values())
                    grades = " ".join(f"{a}={pair[a]['terminal']['score']}" for a in ARMS)
                    print(f"{group['key']} {seed} {cutoff} ms {grades}", flush=True)

    with (run / "replays.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("root", "seed", "search_limit_ms", "arm", "native_ms", "verified_replay_ms",
                         "original_initial_ms", "handoff_hard", "handoff_medium", "handoff_soft",
                         "unassigned", "deliverable", "hard", "medium", "soft"))
        for row in sorted(results, key=lambda r: (r["root"], r["seed"], r["search_limit_ms"], r["arm"])):
            end = row["terminal"]
            writer.writerow((row["root"], row["seed"], row["search_limit_ms"], row["arm"],
                             end["native"]["engine_us"] / 1000, row["replay_ns"] / 1e6,
                             row["original_initial_ns"] / 1e6, *end["handoff"]["score"],
                             end["unassigned"], end["deliverable"], *end["score"]))
    write(run / "summary.json", {"metadata": metadata, "signature": signature, "replay_rows": len(results),
                                "same_initial_routes": dict(reused_start), "targets": targets,
                                "full_request": {ms: archived_quality(rows) for ms, rows in archived.items()}})


if __name__ == "__main__":
    main()
