"""Compare three continuations from one timed Qwen construction and one engine snapshot."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from time import monotonic_ns

from vrp2.bridge import Bridge
from vrp2.episode import Episode
from vrp2.io import ROOT, digest, files_digest, read, write

ARMS = ("native", "rule_repair", "learned_repair")


def branches(bridge, scene_path, cfg, model, seed, limit_s, order):
    started = monotonic_ns()
    limit = round(limit_s * 1e9)
    scene = read(scene_path)
    version = scene["version"]
    ep = Episode(bridge, scene, cfg, seed, "B", model, started=started, deadline=started + limit,
                 rule="scarce", rounds=1)
    while ep.ready() and ep.phase == "construct":
        ep.step()
    checkpoint = ep.snapshot()
    root = bridge.call("verify", version=version, routes=ep.view["routes"], score=ep.view["score"])
    history, case, cache = list(ep.history), ep.case, ep.cache
    if not root["oracle_ok"]:
        raise ValueError("fork point failed the independent oracle")
    shared_ns = monotonic_ns() - started
    trials = {}
    for arm in order:
        # Charge each continuation for the whole shared construction, capture and verification.
        entry = monotonic_ns()
        ep.started = entry - shared_ns
        ep.deadline = ep.started + limit
        ep.restore(deepcopy(checkpoint), cache=cache)
        ep.case = case
        ep.trace, ep.history, ep.metrics = [], list(history), defaultdict(int)
        ep.roles = (True, arm == "learned_repair")
        restored = bridge.call("view")
        if restored["routes"] != root["routes"] or restored["score"] != root["score"]:
            raise ValueError("branch did not resume the shared initial solution")
        if arm == "native" or ep.phase != "remove" or ep.stop_reason is not None:
            warm = ep.finish()
        else:
            warm = ep.run()
        handoff = monotonic_ns()
        available = max(0, (ep.deadline - handoff - ep.reserve_ns) // 1000)
        end = bridge.call("native", version=version, seed=seed, us=available, from_incumbent=True)
        elapsed = monotonic_ns() - ep.started
        events = end.pop("history")
        if not end["oracle_ok"] or end["version"] != version or events[0]["score"] != warm["terminal"]["score"]:
            raise ValueError("fork handoff or independent final verification failed")
        for event in events:
            event["ns"] = handoff - ep.started + event.pop("search_us") * 1000
        actions = Counter(a["phase"] for a in ep.trace if a["status"] == "committed")
        trials[arm] = {"terminal": end, "elapsed_ns": elapsed, "history": warm["history"] + events,
                       "deliverable_on_time": end["deliverable"] and elapsed <= limit,
                       "resumed_routes": digest(restored["routes"]), "rounds": warm["rounds"],
                       "committed": dict(actions)}
    bridge.call("close")
    return {"version": version, "seed": seed, "root": root, "shared_ns": shared_ns, "arms": trials}


def main():
    from vrp2.evaluation import load_selected

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--prior", type=Path, default=ROOT / "runs/first-research")
    cli.add_argument("--model-dir", type=Path, required=True)
    args = cli.parse_args()
    run = args.run
    inputs, classes, measured = (read(run / f) for f in ("inputs.json", "source-classes.json", "summary.json"))
    cfg = read(args.prior / "config.json")
    model, chosen, _, source = load_selected(args.prior, cfg, args.model_dir, "cuda")
    if (digest(inputs) != classes["input_manifest"] or chosen["sha256"] != measured["meta"]["model"]
            or source["engine_hash"] != measured["meta"]["engine_hash"]):
        raise ValueError("source cohort or policy differs from end-to-end replay")
    signature = digest([measured["signature"], digest(classes), files_digest(ROOT, [Path(__file__).resolve()])])
    items = [c for c in inputs["cases"] if classes["cases"][c["key"]]["category"] != "archive_test"]
    limit = inputs["full_budget_s"]
    with Bridge() as bridge:
        branches(bridge, run / items[0]["file"], cfg, model, inputs["seeds"][0], limit, ARMS)
        for i, item in enumerate(items):
            for j, seed in enumerate(inputs["seeds"]):
                path = run / "forks" / f"{item['key']}-{seed}.json.gz"
                if path.exists():
                    cached = read(path)
                    if cached["signature"] != signature or cached["version"] != item["version"]:
                        raise ValueError("cached fork used a different input or runner")
                    continue
                offset = (i + j) % len(ARMS)
                row = branches(bridge, run / item["file"], cfg, model, seed, limit, ARMS[offset:] + ARMS[:offset])
                if row["version"] != item["version"]:
                    raise ValueError("fork input differs from its frozen request")
                write(path, {**row, "signature": signature, "budget_s": limit})
            print("forked", item["key"], flush=True)
    write(run / "forks/manifest.json", {"signature": signature, "end_to_end": measured["signature"],
                                       "cases": len(items), "arms": ARMS, "budget_s": limit})


if __name__ == "__main__":
    main()
