"""Paired, complete-budget evaluation of cold-chain completion."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median

from scripts.dependency_first_feasible import context, get_policy
from vrp2 import dependency as dep
from vrp2.bridge import Bridge
from vrp2.dependency_scenes import generate
from vrp2.io import ENGINE, ROOT, digest, files_digest, read, write

CONFIG = ROOT / "configs/dependency-tail.json"
BASE_CONFIG = ROOT / "configs/dependency-first-feasible.json"


def source(cfg):
    result = context(cfg)
    result["tail_runner_hash"] = files_digest(ROOT, [Path(__file__).resolve()])
    return result


def baseline(prior):
    return {**read(BASE_CONFIG), "measurement": read(prior / "frozen.json")["settings"]}


def measure(cfg, prior, root, items, seeds, arms, mode, *, model=None, checkpoint=None):
    base = baseline(prior)
    scopes = {}
    for arm in arms:
        settings = {**base["measurement"]}
        if arm != "baseline":
            settings.update(tail_fraction=cfg["tail_fraction"], tail_rebuild=arm != "ejection",
                            tail_capacity_first=cfg.get("tail_capacity_first", False) and arm != "repair_no_capacity")
        scopes[arm] = {**base, "measurement": settings}
    revision = source(cfg)
    signature = digest([revision["code_hash"], revision["engine_hash"], revision["tail_runner_hash"],
                        scopes, seeds, arms, checkpoint, items])
    rows = []
    with Bridge() as bridge:
        for i, item in enumerate(items):
            for j, budget in enumerate(cfg["budgets_ms"]):
                for k, seed in enumerate(seeds):
                    offset = (i + j + k) % len(arms)
                    for arm in arms[offset:] + arms[:offset]:
                        path = root / mode / "rows" / f"{item['key']}-{budget}-{seed}-{arm}.json.gz"
                        if path.exists():
                            row = read(path)
                            if row["signature"] != signature:
                                raise ValueError(f"saved result has a different experiment signature: {path.name}")
                        else:
                            row = dep.request(bridge, root / item["file"] if mode == "test" else prior / item["file"],
                                              "L" if arm == "learned" else "R", seed, budget, scopes[arm], model, trace=False)
                            if row["version"] != item["version"]:
                                raise RuntimeError("request differs from its split manifest")
                            row.update(signature=signature, root=item["key"], variant=arm,
                                       checkpoint=checkpoint if arm == "learned" else None)
                            write(path, row)
                        rows.append(row)
                        tail = row["tail"] or {}
                        print(f"{item['key']} {budget} {seed} {arm} delivered={int(row['delivered'])} "
                              f"unassigned={row['terminal']['unassigned']} elapsed_ms={row['elapsed_ns']/1e6:.2f} "
                              f"repair_ms={tail.get('elapsed_ns', 0)/1e6:.2f}", flush=True)
    return rows


def summary(rows):
    stats = {}
    for budget in sorted({row["budget_ms"] for row in rows}):
        arms = {}
        for variant in sorted({row["variant"] for row in rows}):
            trials = [row for row in rows if row["budget_ms"] == budget and row["variant"] == variant]
            hits = [row for row in trials if row["delivered"]]
            tails = [row["tail"] for row in trials if row["tail"]]
            arms[variant] = {
                "n": len(trials), "delivered": len(hits), "timeouts": sum(row["timeout"] for row in trials),
                "oracle_ok": sum(row["terminal"]["oracle_ok"] for row in trials),
                "unassigned_p50": median(row["terminal"]["unassigned"] for row in trials),
                "first_verified_p50_ms": median(row["first_verified_ns"] / 1e6 for row in hits) if hits else None,
                "return_p50_ms": median(row["elapsed_ns"] / 1e6 for row in trials),
                "tail_p50_ms": median(r["elapsed_ns"] / 1e6 for r in tails) if tails else None,
                "tail_ops": dict(Counter(m["operator"] for t in tails for m in t["stats"]["commits"])),
                "other_hard": sum(bool(row["hard_other"]) for row in trials),
                "qwen_p50_ms": median(row["metrics"].get("backbone_ns", 0) / 1e6 for row in trials),
            }
        stats[str(budget)] = arms
    return stats


def save_report(run, mode, rows):
    if not rows:
        raise ValueError("no complete request rows")
    stats = summary(rows)
    write(run / mode / "summary.json", {"runs": len(rows), "budgets": stats})
    with (run / mode / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
        table = csv.writer(f)
        table.writerow(("shift", "budget_ms", "seed", "variant", "delivered", "unassigned", "other_hard",
                        "first_verified_ms", "return_ms", "timeout", "tail_ms", "before_tail", "after_tail"))
        for row in sorted(rows, key=lambda r: (r["root"], r["budget_ms"], r["seed"], r["variant"])):
            tail = row["tail"] or {}
            table.writerow((row["root"], row["budget_ms"], row["seed"], row["variant"], row["delivered"],
                            row["terminal"]["unassigned"], sum(row["hard_other"].values()),
                            row["first_verified_ns"] / 1e6 if row["first_verified_ns"] is not None else None,
                            row["elapsed_ns"] / 1e6, row["timeout"], tail.get("elapsed_ns", 0) / 1e6,
                            tail.get("unassigned_before"), tail.get("unassigned")))
    return stats


def validation_items(prior):
    items = [root for root in read(prior / "split.json")["groups"]["validation"] if root["batches"] == 120]
    if (prior / "regression.json.gz").exists():
        items.append({"key": "chongqing-combined-regression", "file": "regression.json.gz",
                      "version": read(prior / "regression.json.gz")["version"]})
    return items


def freeze(run, prior, cfg):
    train = read(prior / "split.json")
    final = read(run / "split.json")
    trials = read(run / "validation/summary.json")
    known = {row["version"] for group in train["groups"].values() for row in group}
    holdout = [r["version"] for r in final["groups"]["test"]]
    expected = len(cfg["cities"]) * cfg["test_roots_per_city"]
    if set(holdout) & known or len(set(holdout)) != expected or len(holdout) != expected:
        raise ValueError("independent holdout does not match the declared split")
    settings = baseline(prior)["measurement"]
    record = {"source": source(cfg), "config_sha256": digest(cfg), "split_sha256": digest(final),
              "validation_sha256": digest(trials), "baseline_measurement": settings,
              "tail_action": dep.TAIL_ACTION, "tail_fraction": cfg["tail_fraction"],
              "capacity_action": dep.CAPACITY_ACTION if cfg.get("tail_capacity_first", False) else None,
              "checkpoint": read(prior / "frozen.json")["checkpoint_sha256"]}
    frozen = run / "frozen.json"
    if frozen.exists() and read(frozen) != record:
        raise ValueError("a different follow-up is already frozen")
    write(frozen, record)


def evaluate(run, prior, cfg, model_dir, device):
    frozen = read(run / "frozen.json")
    split = read(run / "split.json")
    current = source(cfg)
    if (any(frozen["source"][k] != current[k] for k in ("engine_hash", "code_hash", "tail_runner_hash"))
            or frozen["config_sha256"] != digest(cfg) or frozen["split_sha256"] != digest(split)
            or frozen["baseline_measurement"] != baseline(prior)["measurement"]):
        raise ValueError("experiment source or inputs differ from the freeze")
    edition = read(prior / "frozen.json")["checkpoint"]
    policy = checkpoint = cold = None
    arms = ("repair_no_capacity" if cfg.get("tail_capacity_first", False) else "baseline", "repair")
    if model_dir is not None:
        policy, checkpoint, cold = get_policy(prior, read(BASE_CONFIG), edition, model_dir, device)
        if checkpoint != frozen["checkpoint"]:
            raise ValueError("archived Qwen checkpoint differs from the freeze")
        arms += ("learned",)
    rows = measure(cfg, prior, run, split["groups"]["test"], cfg["seeds"], arms, "test",
                   model=policy, checkpoint=checkpoint)
    save_report(run, "test", rows)
    write(run / "test/worker.json", {"arms": arms, "cold_ns": cold, "checkpoint": checkpoint})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--config", default=CONFIG, type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--roads", type=Path, default=ENGINE / "corpus/city-industry-matrix/roads")
    sub.add_parser("validate")
    sub.add_parser("freeze")
    final = sub.add_parser("evaluate")
    final.add_argument("--model-dir", type=Path)
    final.add_argument("--device", default="cuda")
    arg = parser.parse_args()
    cfg = read(arg.config)
    if arg.command == "prepare":
        generate(arg.run, cfg, arg.roads)
    elif arg.command == "validate":
        items = validation_items(arg.prior)
        arms = (("repair_no_capacity", "repair") if cfg.get("tail_capacity_first", False)
                else ("baseline", "ejection", "repair"))
        rows = measure(cfg, arg.prior, arg.run, items, cfg["seeds"][:1],
                       arms, "validation")
        save_report(arg.run, "validation", rows)
    elif arg.command == "freeze":
        freeze(arg.run, arg.prior, cfg)
    else:
        evaluate(arg.run, arg.prior, cfg, arg.model_dir, arg.device)


if __name__ == "__main__":
    main()
