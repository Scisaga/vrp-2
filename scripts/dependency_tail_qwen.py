"""Collect, train and evaluate Qwen at one shared cold-chain tail choice point."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import monotonic_ns

from scripts.dependency_first_feasible import context as prior_context
from vrp2 import tail_decision as td
from vrp2.bridge import Bridge
from vrp2.dependency import hard_breakdown
from vrp2.dependency_scenes import generate
from vrp2.io import ENGINE, ROOT, digest, files_digest, read, write

CONFIG = ROOT / "configs/dependency-tail-qwen.json"
RULES = ("margin", "slack", "short", "enum")
DEFAULT_RULE = td.CONTINUATION


def provenance(cfg):
    src = prior_context(cfg)
    src["tail_runner_hash"] = files_digest(ROOT, [Path(__file__).resolve()])
    return src


def earlier_sets(prior):
    return [read(p) for p in (prior / "split.json", *(prior.parent / k / "split.json" for k in
            ("dependency-tail", "dependency-tail-capacity"))) if p.exists()]


def membership(run, prior, cfg):
    split = read(run / "split.json")
    groups = split["groups"]
    versions = [x["version"] for items in groups.values() for x in items]
    old = {x["version"] for old_split in earlier_sets(prior) for rows in old_split["groups"].values() for x in rows}
    if len(set(versions)) != len(versions) or set(versions) & old:
        raise ValueError("the new train/validation/test groups overlap")
    if len(groups["test"]) != len(cfg["cities"]) * cfg["test_roots_per_city"]:
        raise ValueError("formal holdout size differs from the declared config")
    return split


def train_items(run, prior, split, *, cq=True):
    items = [(row["key"], run / row["file"], row["version"]) for row in split["groups"]["train"]]
    items.extend((f"prior-{row['key']}", prior / row["file"], row["version"])
                 for row in read(prior / "split.json")["groups"]["train"] if row["batches"] == 120)
    if cq:
        path = prior / "regression.json.gz"
        items.append(("chongqing-combined-regression", path, read(path)["version"]))
    return items


def snapshot_record(bridge, version, menu, cutoff, *, recent=None, snapshot=None):
    snapshot = bridge.call("snapshot") if snapshot is None else snapshot
    return {"snapshot": snapshot, "entry_hash": td.state_hash(snapshot), "pool_hash": td.candidate_hash(menu),
            "context": td.context_for(bridge, version, menu, cutoff, recent)}


def regenerate(bridge, version, record, settings):
    bridge.call("restore", state=record["snapshot"])
    restored = td.menu_for(bridge, version, monotonic_ns() + 2_000_000_000, settings)
    if td.candidate_hash(restored) != record["pool_hash"]:
        raise RuntimeError("candidate menu differs after restoring the same snapshot")
    return restored


def label_branches(bridge, scene, record, cfg, *, reorder_preparation=False, save_witness=False):
    """Branch from the same state; only committed first moves start a continuation."""
    version, settings = scene["version"], cfg["measurement"]
    branches = []
    for choice in record["context"]["candidates"]:
        began = monotonic_ns()
        restored = regenerate(bridge, version, record, settings)
        started = monotonic_ns()
        cutoff = started + cfg["sampling"]["branch_ms"] * 1_000_000
        result = td.execute(bridge, version, restored, [choice["id"]], cutoff, settings["work"],
                            reorder_preparation=reorder_preparation)
        legal = result["status"] == "committed"
        follow = None
        if legal and not result["deliverable"]:
            follow = td.run_tail(bridge, version, cutoff, settings, td.CONTINUATION, work=settings["work"] - result["work"],
                                 rounds=settings["rounds"] - 1, record_order=False)
        verified = bridge.call("finish", version=version)
        now = monotonic_ns()
        delivered = legal and verified["deliverable"] and now <= cutoff
        work = result["work"] + (follow["work"] if follow else 0)
        if work > settings["work"] or (legal and result["unassigned"] !=
                record["context"]["unassigned"] - choice["missing"]):
            raise RuntimeError("invalid counterfactual work or anchor completion")
        branches.append({"id": choice["id"], "legal": legal, "delivered": delivered,
                         "first_verified_ns": now - started if delivered else None,
                         "reason": result["trials"][0]["status"] if result["trials"] else result["stop"],
                         "score": verified["score"], "unassigned": verified["unassigned"],
                         "hard_other": hard_breakdown(scene["frozen_request"]["problem"]["weights"], verified["constraints"]),
                         "work": work, "first_trial": result["trials"][0] if result["trials"] else None,
                         "elapsed_ns": now - started, "restore_ns": started - began})
        if save_witness and delivered:
            branches[-1]["routes"] = verified["routes"]
    bridge.call("restore", state=record["snapshot"])
    return branches


def save_branches(bridge, path, scene, cfg, record, *, genuine=True, from_model=False):
    branches = label_branches(bridge, scene, record, cfg)
    row = {**record, "genuine": genuine, "from_model": from_model, "labels": td.LABELS,
           "version": scene["version"], "branches": branches}
    write(path, row)
    print(f"{path.stem} half={record['context']['coverage']['partial_entered']} branches={len(branches)} "
          f"legal={sum(r['legal'] for r in branches)} full={sum(r['delivered'] for r in branches)} "
          f"self={int(from_model)}", flush=True)
    return row


def collect_controlled(bridge, run, cfg, split):
    path = run / "labels/initial"
    for index, root in enumerate(split["groups"]["train"][::3]):
        target = path / f"{root['key']}-controlled.json.gz"
        if target.exists():
            continue
        scene = read(run / root["file"])
        witness = read(run / "certificates" / f"{root['key']}.json.gz")["witnesses"][0]["routes"]
        pairs = scene["frozen_request"]["problem"]["relatedPairs"]
        partners = defaultdict(list)
        for link in pairs:
            partners[link.get("first", 0)].append(link.get("second", 0))
        absent = set(next(iter(partners.values()))[-2:]) | set(list(partners.values())[17 + index][-1:])
        routes = [[t for t in stops if t not in absent] for stops in witness]
        bridge.call("load_frozen", version=scene["version"], request={**scene["frozen_request"],
                    "initialSolution": {"routes": [{"agent": a, "tickets": r} for a, r in enumerate(routes) if r]}})
        bridge.call("joint_begin", seed=cfg["seeds"][0])
        cutoff = monotonic_ns() + 1_000_000_000
        menu = td.menu_for(bridge, scene["version"], cutoff, cfg["measurement"])
        if menu["candidates"]:
            state = snapshot_record(bridge, scene["version"], menu, cutoff)
            save_branches(bridge, target, scene, cfg, state, genuine=False)
        bridge.call("close")


def collect(run, prior, cfg, split, stage, *, model=None):
    settings = cfg["measurement"]
    seeds = cfg["sampling"]["seeds" if stage == "initial" else "self_seeds"]
    folder = run / "labels" / stage
    remaining = cfg["sampling"]["states_after_commit"]
    with Bridge() as bridge:
        for key, path, version in train_items(run, prior, split, cq=stage == "initial"):
            for seed in seeds:
                key_seed = f"{key}-{seed}"
                marker = folder / f"{key_seed}.done.json"
                if marker.exists():
                    continue
                forced = td.prepare(bridge, path, seed, cfg["budgets_ms"][-1], cfg, monotonic_ns(), save=True)
                captures = []
                if stage == "initial":
                    menu = td.menu_for(bridge, version, forced["tail_cutoff"], settings)
                    if menu["candidates"]:
                        captures.append(snapshot_record(bridge, version, menu, forced["tail_cutoff"], snapshot=forced["initial"]))
                elif not forced["delivered"]:
                    seen_model = False

                    def observer(menu, order, selector, scores, recent):
                        nonlocal seen_model
                        if seen_model and recent.get("status") == "committed" and len(captures) < remaining:
                            current = snapshot_record(bridge, version, menu, forced["tail_cutoff"], recent=recent)
                            captures.append(current)
                        seen_model |= selector == "qwen"
                        return False

                    trace = td.run_tail(bridge, version, forced["tail_cutoff"], settings, DEFAULT_RULE,
                                        model=model, observer=observer)
                    if trace["model_used"]:
                        write(run / "collection" / f"{key_seed}.json.gz", trace)
                for i, state in enumerate(captures):
                    save_branches(bridge, folder / f"{key_seed}-{i}.json.gz", forced["scene"], cfg,
                                  state, from_model=stage == "self")
                bridge.call("close")
                write(marker, {"version": version, "captured": len(captures)})
                if not captures:
                    print(f"{key_seed} collected=0 stage={stage}", flush=True)
        if stage == "initial":
            collect_controlled(bridge, run, cfg, split)


def ranks(order, branches):
    lookup = {b["id"]: b for b in branches}
    found = {}
    for name, field in (("local", "legal"), ("global", "delivered")):
        first = next(((rank, lookup[c]) for rank, c in enumerate(order, 1) if lookup[c][field]), None)
        found[name] = {"rank": first[0], "id": first[1]["id"]} if first else None
    return found


def trial(bridge, scene, record, cfg, order):
    version, settings = scene["version"], cfg["measurement"]
    restored = regenerate(bridge, version, record, settings)
    started = monotonic_ns()
    cutoff = started + cfg["sampling"]["branch_ms"] * 1_000_000
    first = td.execute(bridge, version, restored, order, cutoff, settings["work"])
    extra = None
    if first["status"] == "committed" and not first["deliverable"]:
        extra = td.run_tail(bridge, version, cutoff, settings, td.CONTINUATION, work=settings["work"] - first["work"],
                            rounds=settings["rounds"] - 1, record_order=False)
    verified = bridge.call("finish", version=version)
    elapsed = monotonic_ns() - started
    work = first["work"] + (extra["work"] if extra else 0)
    if work > settings["work"]:
        raise RuntimeError("fixed-snapshot exact work limit exceeded")
    exact = sum(x["ns"] for x in first["trials"]) + (
        sum(x["ns"] for h in extra["trail"] for x in h["trials"]) if extra else 0)
    return {"work": work, "elapsed_ns": elapsed, "exact_ns": exact, "first": first, "follow": extra,
            "delivered": verified["deliverable"] and monotonic_ns() <= cutoff, "oracle": verified["oracle_ok"],
            "score": verified["score"], "unassigned": verified["unassigned"]}


def fixed(run, cfg, items, seeds, mode, *, model=None, rule=DEFAULT_RULE, sha=None, archived=False):
    folder = run / mode / "snapshots"
    settings = cfg["measurement"]
    validation = mode.startswith("validation")
    rows = []
    with Bridge() as bridge:
        for name, path, version in items:
            for ms in cfg["budgets_ms"]:
                for seed in seeds:
                    output = folder / f"{name}-{ms}-{seed}.json.gz"
                    if output.exists():
                        row = read(output)
                        if row["checkpoint"] != sha or row["rule"] != rule or row["version"] != version:
                            raise ValueError("stale archived snapshot comparison")
                        rows.append(row)
                        continue
                    if archived:
                        scene = read(path)
                        bridge.call("load_frozen", request=scene["frozen_request"], version=version)
                        bridge.call("joint_begin", seed=seed)
                        initial = bridge.call("snapshot")
                        forced = {"initial": initial, "scene": scene, "delivered": bool(initial["deliverable"]),
                                  "tail_cutoff": monotonic_ns() + int(ms * 400_000), "construction_stop": "archived_tail"}
                    else:
                        forced = td.prepare(bridge, path, seed, ms, cfg, monotonic_ns(), save=True)
                    menu = td.menu_for(bridge, version, monotonic_ns() + 2_000_000_000, settings)
                    record = snapshot_record(bridge, version, menu, forced["tail_cutoff"], snapshot=forced["initial"])
                    labels = label_branches(bridge, forced["scene"], record, cfg)
                    metrics = defaultdict(int)
                    choosing = list(RULES) if validation else [rule]
                    orders = {key: td.rule_order(menu, key) for key in choosing}
                    scores = model.choose(record["context"], metrics) if model is not None and menu["candidates"] else []
                    orders["Q"] = td.model_order(menu, scores)
                    comparisons = {key: ranks(order, labels) for key, order in orders.items()}
                    execution = {}
                    if not validation:
                        for key in (rule, "Q") if (seed + ms) % 2 else ("Q", rule):
                            execution[key] = trial(bridge, forced["scene"], record, cfg, orders[key])
                    row = {**record, "branches": labels, "name": name, "version": version, "seed": seed,
                           "budget_ms": ms, "rule": rule, "checkpoint": sha, "orders": orders, "scores": scores,
                           "ranks": comparisons, "execution": execution, "metrics": dict(metrics),
                           "already_delivered": forced["delivered"], "construction_stop": forced["construction_stop"]}
                    write(output, row)
                    rows.append(row)
                    bridge.call("close")
                    print(f"snapshot {name} {ms} {seed} n={len(labels)} half={menu['coverage']['partial_entered']} "
                          f"local={sum(b['legal'] for b in labels)} global={sum(b['delivered'] for b in labels)}", flush=True)
    return rows


def fixed_summary(rows):
    def method(key, scope):
        result = {}
        for tag in ("local", "global"):
            positions = [row["ranks"][key][tag]["rank"] if row["ranks"][key][tag] else None for row in scope]
            hits = [p for p in positions if p is not None]
            result[tag] = {"hits": {str(k): sum(p <= k for p in hits) for k in (16, 64, 128)},
                           "rank_p50": median(hits) if hits else None, "resolved": len(hits)}
        actual = [r["execution"][key] for r in scope if key in r["execution"]]
        result["equal_work"] = {"delivered": sum(r["delivered"] for r in actual),
                                "work_p50": median(r["work"] for r in actual) if actual else None}
        return result

    result = {}
    for label, scope in (("all", rows), ("half", [r for r in rows if r["context"]["coverage"]["partial_entered"]])):
        coverage = Counter()
        reasons = Counter()
        for row in scope:
            stats = row["context"]["coverage"]
            coverage.update({k: v for k, v in stats.items() if k != "cutoff"})
            coverage.update({f"cutoff_{stats['cutoff']}": 1})
            reasons.update(b["reason"] for b in row["branches"] if not b["legal"] and b["reason"] is not None)
        result[label] = {"n": len(scope), "already_delivered": sum(r["already_delivered"] for r in scope),
                         "with_local": sum(any(b["legal"] for b in r["branches"]) for r in scope),
                         "with_global": sum(any(b["delivered"] for b in r["branches"]) for r in scope),
                         "candidates": sum(len(r["branches"]) for r in scope), "coverage": dict(coverage),
                         "failure": dict(reasons),
                         "methods": {k: method(k, scope) for k in rows[0]["orders"]} if rows else {}}
    return result


def choose_rule(rows):
    # Use fixed validation states only, and prioritize verified delivery.
    def rank(key):
        found = [r["ranks"][key] for r in rows]
        return (sum(f["global"] is not None for f in found),
                sum(1 / f["global"]["rank"] for f in found if f["global"]),
                sum(f["local"] is not None for f in found),
                sum(1 / f["local"]["rank"] for f in found if f["local"]))
    return max(RULES, key=rank)


def frozen_record(run, cfg, split, source, validation, *, rule, checkpoint):
    return {"split": digest(split), "config": digest(cfg), "rule": rule, "checkpoint": checkpoint,
            "source": source, "validation": digest(validation), "features": td.FEATURES,
            "actions": td.ACTIONS, "labels": td.LABELS}


def full_pair(run, cfg, items, frozen, model):
    path = run / "test" / "rows"
    rows = []
    with Bridge() as bridge:
        for idx, (name, source, version) in enumerate(items):
            for j, ms in enumerate(cfg["budgets_ms"]):
                for k, seed in enumerate(cfg["seeds"]):
                    order = ("R", "Q") if (idx + j + k) % 2 == 0 else ("Q", "R")
                    for arm in order:
                        output = path / f"{name}-{ms}-{seed}-{arm}.json.gz"
                        if output.exists():
                            row = read(output)
                            if row["frozen"] != digest(frozen) or row["version"] != version:
                                raise ValueError("existing paired row differs from this experiment")
                        else:
                            row = td.request(bridge, source, seed, ms, cfg, frozen["rule"],
                                             model=model if arm == "Q" else None)
                            if row["version"] != version:
                                raise ValueError("formal input does not match its frozen version")
                            row.update(name=name, arm=arm, frozen=digest(frozen))
                            write(output, row)
                        rows.append(row)
                        print(f"request {name} {ms} {seed} {arm} full={int(row['delivered'])} "
                              f"unassigned={row['terminal']['unassigned']} wall={row['elapsed_ns']/1e6:.2f} "
                              f"qwen={(row['metrics'].get('backbone_ns', 0))/1e6:.2f}", flush=True)
    return rows


def paired_summary(run, rows):
    pairs, stats = defaultdict(dict), {}
    for row in rows:
        pairs[row["name"], row["budget_ms"], row["seed"]][row["arm"]] = row
    for ms in sorted({r["budget_ms"] for r in rows}):
        group = [pair for (_, b, _), pair in pairs.items() if b == ms]
        crossed = [pair for pair in group if pair["R"]["entry_hash"] != pair["Q"]["entry_hash"]]
        combined = [p for p in group if p["R"]["delivered"] and p["Q"]["delivered"]]
        stats[str(ms)] = {"entry_mismatch": len(crossed), "paired_first_delta_ms": [
            (p["Q"]["first_verified_ns"] - p["R"]["first_verified_ns"]) / 1e6 for p in combined],
            "only_Q": sum(p["Q"]["delivered"] and not p["R"]["delivered"] for p in group),
            "only_R": sum(p["R"]["delivered"] and not p["Q"]["delivered"] for p in group)}
        for arm in ("R", "Q"):
            trials = [p[arm] for p in group]
            hits = [r for r in trials if r["delivered"]]
            stats[str(ms)][arm] = {"n": len(trials), "delivered": len(hits),
                                  "timeouts": sum(r["timeout"] for r in trials),
                                  "unassigned_p50": median(r["terminal"]["unassigned"] for r in trials),
                                  "first_ms_p50": median(r["first_verified_ns"] / 1e6 for r in hits) if hits else None,
                                  "return_ms_p50": median(r["elapsed_ns"] / 1e6 for r in trials),
                                  "model_requests": sum(r["metrics"].get("head_calls", 0) > 0 for r in trials),
                                  "work_p50": median(r["tail"]["work"] if r["tail"] else 0 for r in trials),
                                  "metric_p50": {key: median(r["metrics"].get(key, 0) for r in trials)
                                                 for key in ("decode_load_ns", "construction_ns", "common_ns", "snapshot_ns",
                                                             "backbone_ns", "relations_ns", "heads_ns", "menu_ns", "context_ns",
                                                             "exact_ns", "route_trials", "full_trials")}}
    write(run / "test/summary.json", {"runs": len(rows), "budgets": stats})
    with (run / "test/pairs.csv").open("w", encoding="utf-8", newline="") as stream:
        output = csv.writer(stream)
        output.writerow(("shift", "budget_ms", "seed", "arm", "delivered", "unassigned", "score_hard",
                         "first_verified_ms", "wall_ms", "timeout", "same_entry", "work", "qwen_ms"))
        for (name, ms, seed), pair in sorted(pairs.items()):
            same = pair["R"]["entry_hash"] == pair["Q"]["entry_hash"]
            for arm in ("R", "Q"):
                r = pair[arm]
                output.writerow((name, ms, seed, arm, r["delivered"], r["terminal"]["unassigned"],
                                 r["terminal"]["score"][0], r["first_verified_ns"] / 1e6 if r["first_verified_ns"] else None,
                                 r["elapsed_ns"] / 1e6, r["timeout"], same, r["tail"]["work"] if r["tail"] else 0,
                                 r["metrics"].get("backbone_ns", 0) / 1e6))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--config", default=CONFIG, type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--roads", type=Path, default=ENGINE / "corpus/city-industry-matrix/roads")
    for name in ("collect", "train"):
        sub.add_parser(name).add_argument("stage", choices=("initial", "self"))
    for name in ("validate", "freeze", "evaluate", "fixed"):
        sub.add_parser(name)
    arg = parser.parse_args()
    run, prior, cfg = arg.run, arg.prior, read(arg.config)
    if arg.command == "prepare":
        generate(run, cfg, arg.roads)
        membership(run, prior, cfg)
        return
    split = membership(run, prior, cfg)
    src = provenance(cfg)
    if arg.command == "collect" and arg.stage == "initial":
        collect(run, prior, cfg, split, "initial")
        return
    from vrp2 import tail_training as learn

    checkpoint = run / "checkpoints" / ("initial.pt" if arg.command == "collect" else "self.pt")
    if arg.command == "train":
        known = {v for _, _, v in train_items(run, prior, split)}
        learn.train(run, prior, cfg, src, arg.model_dir, arg.device, arg.stage, known)
        return
    sha = learn.sha_file(checkpoint)
    if arg.command == "freeze":
        v = read(run / "validation/summary.json")
        if v["checkpoint"] != sha:
            raise ValueError("validation used a different tail checkpoint")
        frozen = frozen_record(run, cfg, split, src, v, rule=v["rule"], checkpoint=sha)
        path = run / "frozen.json"
        if path.exists() and read(path) != frozen:
            raise ValueError("this run has already been frozen")
        write(path, frozen)
        return
    model, sha, cold = learn.load_timed(arg.model_dir, cfg, arg.device, checkpoint, src)
    if arg.command == "collect":
        collect(run, prior, cfg, split, "self", model=model)
        return
    if arg.command == "validate":
        vals = [(r["key"], run / r["file"], r["version"]) for r in split["groups"]["validation"]]
        rows = fixed(run, cfg, vals, cfg["seeds"][:2], "validation", model=model, sha=sha)
        archive = run / "archived-validation.json"
        restored = []
        if archive.exists():
            old = {r["version"] for s in earlier_sets(prior)[1:] for r in s["groups"]["test"]}
            cases = read(archive)
            if any(c["version"] not in old for c in cases):
                raise ValueError("archived validation can only use the previous tail cohorts")
            items = [(c["key"], run / c["file"], c["version"]) for c in cases]
            restored = fixed(run, cfg, items, cfg["seeds"][:1], "validation-archive", model=model, sha=sha, archived=True)
        winner = choose_rule(rows + restored)
        write(run / "validation/summary.json", {"checkpoint": sha, "rule": winner, "fixed": fixed_summary(rows),
                                                "archive": fixed_summary(restored) if restored else None,
                                                "archive_manifest": digest(read(archive)) if restored else None})
        print(f"frozen candidate rule={winner}", flush=True)
        return
    frozen = read(run / "frozen.json")
    expected = frozen_record(run, cfg, split, src, read(run / "validation/summary.json"),
                             rule=frozen["rule"], checkpoint=sha)
    keys = ("engine_hash", "code_hash", "runner_hash", "tail_runner_hash")
    if any(frozen["source"][k] != src[k] for k in keys) or {**expected, "source": frozen["source"]} != frozen:
        raise ValueError("formal source, model or inputs differ from the freeze")
    items = [(r["key"], run / r["file"], r["version"]) for r in split["groups"]["test"]]
    if arg.command == "fixed":
        rows = fixed(run, cfg, items, cfg["seeds"], "fixed", rule=frozen["rule"], model=model, sha=sha)
        write(run / "fixed/summary.json", {"checkpoint": sha, "cold_ns": cold, "rows": len(rows),
                                          "results": fixed_summary(rows)})
    else:
        rows = full_pair(run, cfg, items, frozen, model)
        paired_summary(run, rows)
        write(run / "test/worker.json", {"checkpoint": sha, "cold_ns": cold})


if __name__ == "__main__":
    main()
