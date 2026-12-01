"""Train and test one whole-shift Qwen decision under a complete request clock."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import monotonic_ns

from scripts.dependency_first_feasible import context
from vrp2 import whole_shift
from vrp2.bridge import Bridge
from vrp2.dependency_scenes import generate
from vrp2.io import ENGINE, ROOT, digest, files_digest, read, write
from vrp2.shift_features import ACTIONS, FEATURES

CONFIG = ROOT / "configs/dependency-whole-shift.json"
PRECEDING = ("dependency-first-feasible", "dependency-tail", "dependency-tail-capacity", "dependency-tail-qwen")


def check_split(run, prior, cfg):
    split = read(run / "split.json")
    versions = [r["version"] for roots in split["groups"].values() for r in roots]
    known = {r["version"] for name in PRECEDING if (prior.parent / name / "split.json").exists()
             for roots in read(prior.parent / name / "split.json")["groups"].values() for r in roots}
    if set(versions) & known or len(set(versions)) != len(versions):
        raise ValueError("overlapping whole-shift roots")
    if len(split["groups"]["test"]) != len(cfg["cities"]) * cfg["test_roots_per_city"]:
        raise ValueError("wrong test set size")
    return split


def calibration(run, split, cfg):
    rows = []
    with Bridge() as bridge:
        for item in split["groups"]["validation"]:
            scene = read(run / item["file"])
            version = scene["version"]
            for spread in (False, True):
                bridge.call("load_frozen", version=version, request=scene["frozen_request"])
                bridge.call("joint_begin", seed=cfg["seeds"][0])
                began = monotonic_ns()
                whole_shift.construct(bridge, version, cfg["seeds"][0], began + 1_000_000_000, spread=spread)
                scored = bridge.call("finish", version=version)
                elapsed = monotonic_ns() - began
                rows.append({"root": item["key"], "spread": spread, "delivered": scored["deliverable"],
                             "unassigned": scored["unassigned"], "score": scored["score"], "elapsed_ns": elapsed})
                bridge.call("close")

    def rank(spread):
        tests = [r for r in rows if r["spread"] == spread]
        return (sum(r["delivered"] for r in tests), -sum(r["unassigned"] for r in tests),
                tuple(sum(r["score"][level] for r in tests) for level in range(3)))

    return {"spread": max((False, True), key=rank), "rows": rows}


def measure(run, roots, cfg, mode, seed_set, policy, spread, signature):
    rows = []
    with Bridge() as bridge:
        for i, item in enumerate(roots):
            for j, ms in enumerate(cfg["budgets_ms"]):
                for k, seed in enumerate(seed_set):
                    arms = ("R", "Q") if (i + j + k) % 2 == 0 else ("Q", "R")
                    for arm in arms:
                        path = run / mode / "rows" / f"{item['key']}-{ms}-{seed}-{arm}.json.gz"
                        if path.exists():
                            row = read(path)
                            if row["signature"] != signature or row["version"] != item["version"]:
                                raise ValueError("existing paired trace has a different freeze")
                        else:
                            row = whole_shift.request(bridge, run / item["file"], seed, ms, cfg,
                                                      model=policy if arm == "Q" else None, spread=spread)
                            if row["version"] != item["version"]:
                                raise ValueError("whole-shift request differs from its manifest")
                            row.update(root=item["key"], arm=arm, signature=signature)
                            write(path, row)
                        rows.append(row)
                        print(f"{mode} {item['key']} {ms} {seed} {arm} seed_missing={row['initial']['unassigned']} "
                              f"end_missing={row['terminal']['unassigned']} delivered={int(row['delivered'])} "
                              f"wall_ms={row['elapsed_ns']/1e6:.2f}", flush=True)
    return rows


def summarize(rows):
    paired = defaultdict(dict)
    for row in rows:
        paired[row["budget_ms"], row["root"], row["seed"]][row["arm"]] = row
    result = {}
    for ms in sorted({r["budget_ms"] for r in rows}):
        pairs = [pair for (budget, _, _), pair in paired.items() if budget == ms]
        both = [p for p in pairs if p["R"]["delivered"] and p["Q"]["delivered"]]
        report = {
            "only_Q": sum(p["Q"]["delivered"] and not p["R"]["delivered"] for p in pairs),
            "only_R": sum(p["R"]["delivered"] and not p["Q"]["delivered"] for p in pairs),
            "paired_first_verified_delta_ms": [
                (p["Q"]["first_verified_ns"] - p["R"]["first_verified_ns"]) / 1e6 for p in both],
        }
        for phase in ("initial", "terminal"):
            wins = Counter()
            for pair in pairs:
                a, b = (pair[k][phase]["score"] for k in ("R", "Q"))
                wins["Q" if b > a else "R" if a > b else "tie"] += 1
            report[f"{phase}_better"] = dict(wins)
        for arm in ("R", "Q"):
            trials = [p[arm] for p in pairs]
            hits = [r for r in trials if r["delivered"]]
            agreement = [r["agreement"] for r in trials if r["agreement"]]
            report[arm] = {"n": len(trials), "delivered": len(hits), "timeout": sum(r["timeout"] for r in trials),
                           "initial_full": sum(r["initial"]["deliverable"] for r in trials),
                           "initial_unassigned_p50": median(r["initial"]["unassigned"] for r in trials),
                           "initial_ms_p50": median(r["initial_ns"] / 1e6 for r in trials),
                           "terminal_unassigned_p50": median(r["terminal"]["unassigned"] for r in trials),
                           "first_verified_ms_p50": median(r["first_verified_ns"] / 1e6 for r in hits) if hits else None,
                           "agreement": {k: sum(a[k] for a in agreement) for k in ("initial_assigned", "top1", "top3")},
                           "metric_p50_ms": {k: median(r["metrics"].get(k, 0) for r in trials) / 1e6
                                             for k in ("load_ns", "encoding_ns", "relations_ns", "backbone_ns", "heads_ns",
                                                       "prediction_decode_ns", "constructor_ns", "repair_ns")},
                           "model_calls": sum(r["metrics"].get("backbone_calls", 0) for r in trials)}
        result[str(ms)] = report
    return result


def save_pairs(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("root", "budget_ms", "seed", "arm", "initial_full", "initial_unassigned",
                         "initial_ms", "initial_hard", "initial_medium", "initial_soft", "on_time_full",
                         "first_verified_ms", "end_unassigned", "hard", "medium", "soft", "wall_ms", "timeout"))
        for row in sorted(rows, key=lambda r: (r["root"], r["budget_ms"], r["seed"], r["arm"])):
            first = row["first_verified_ns"]
            writer.writerow((row["root"], row["budget_ms"], row["seed"], row["arm"], row["initial"]["deliverable"],
                             row["initial"]["unassigned"], row["initial_ns"] / 1e6, *row["initial"]["score"],
                             row["delivered"], first / 1e6 if first else None, row["terminal"]["unassigned"],
                             *row["terminal"]["score"], row["elapsed_ns"] / 1e6, row["timeout"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--device", default="cuda")
    actions = cli.add_subparsers(dest="action", required=True)
    prep = actions.add_parser("prepare")
    prep.add_argument("--roads", type=Path, default=ENGINE / "corpus/city-industry-matrix/roads")
    for action in ("train", "validate", "evaluate"):
        actions.add_parser(action)
    arg = cli.parse_args()
    cfg = read(CONFIG)
    run, prior = arg.run, arg.prior
    if arg.action == "prepare":
        generate(run, cfg, arg.roads)
        check_split(run, prior, cfg)
        return
    split = check_split(run, prior, cfg)
    source = context(cfg)
    source["whole_shift_runner"] = files_digest(ROOT, [Path(__file__).resolve()])
    from vrp2 import shift_policy as learn

    if arg.action == "train":
        learn.fit(run, prior, cfg, split, source, arg.model_dir, arg.device)
        return
    started = monotonic_ns()
    path = run / "checkpoints/shift.pt"
    policy = learn.load(arg.model_dir, cfg, arg.device, path, source)
    if policy.gpu:
        learn.torch.cuda.synchronize(policy.device)
    cold_ns = monotonic_ns() - started
    checkpoint = learn.sha_file(path)
    common = {"config": digest(cfg), "split": digest(split), "checkpoint": checkpoint,
              "features": FEATURES, "actions": ACTIONS, "labels": learn.LABELS, "source": source}
    if arg.action == "validate":
        calibrated = calibration(run, split, cfg)
        spread = calibrated["spread"]
        rows = measure(run, split["groups"]["validation"], cfg, "validation", cfg["seeds"][:1], policy, spread,
                       digest([common, spread]))
        review = {"cold_ns": cold_ns, "summary": summarize(rows), "calibration": calibrated, "runs": len(rows)}
        write(run / "validation/summary.json", review)
        save_pairs(run / "validation/pairs.csv", rows)
        frozen = {**common, "spread": spread, "validation": digest(review)}
        if (run / "frozen.json").exists() and read(run / "frozen.json") != frozen:
            raise ValueError("use a separate run for a different freeze")
        write(run / "frozen.json", frozen)
        return
    frozen = read(run / "frozen.json")
    if {**common, "spread": frozen["spread"], "validation": digest(read(run / "validation/summary.json"))} != frozen:
        raise ValueError("validation, data, model, or source changed after the freeze")
    rows = measure(run, split["groups"]["test"], cfg, "test", cfg["seeds"], policy, frozen["spread"], digest(frozen))
    write(run / "test/summary.json", {"cold_ns": cold_ns, "runs": len(rows), "budgets": summarize(rows)})
    save_pairs(run / "test/pairs.csv", rows)


if __name__ == "__main__":
    main()
