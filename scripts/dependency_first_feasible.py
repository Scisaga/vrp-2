"""Prepare, train, freeze and evaluate the shared cold-chain decision experiment."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic_ns

from vrp2 import dependency as dep
from vrp2.bridge import Bridge
from vrp2.dependency_scenes import generate
from vrp2.io import DEPENDENCY_ENGINE_REVISION, ENGINE, ROOT, digest, files_digest, provenance, read, write

CONFIG = ROOT / "configs/dependency-first-feasible.json"


def context(config):
    source = provenance(DEPENDENCY_ENGINE_REVISION)
    source["runner_hash"] = files_digest(ROOT, [Path(__file__).resolve(), ROOT / "scripts/historical_replay.py"])
    source["experiment_config_sha256"] = digest(config)
    return source


def collect(run, cfg, edition, model_dir, device, sizes):
    from vrp2.sampling import collect_dependency, collect_dependency_focus

    source = context(cfg)
    if edition == "initial":
        return collect_dependency(run, cfg, edition, "joint-rule", sizes=sizes)
    if edition == "focus":
        from vrp2.training import sha_file
        return collect_dependency_focus(run, cfg, sha_file(run / "checkpoints/self.pt"))
    from vrp2.training import load_dependency_model, sha_file

    path = run / "checkpoints/initial.pt"
    policy = load_dependency_model(model_dir, cfg, device, path, source)
    return collect_dependency(run, cfg, edition, sha_file(path), policy=policy, sizes=sizes)


def train(run, cfg, edition, model_dir, device):
    from vrp2.training import fit_dependency

    source = context(cfg)
    parent_name = {"self": "initial", "focus": "self"}.get(edition)
    parent = run / "checkpoints" / f"{parent_name}.pt" if parent_name else None
    return fit_dependency(run, cfg, model_dir, device, source, edition, parent=parent)


def get_policy(run, cfg, edition, model_dir, device):
    from vrp2.training import load_dependency_model, sha_file

    path = run / "checkpoints" / f"{edition}.pt"
    started = monotonic_ns()
    policy = load_dependency_model(model_dir, cfg, device, path, context(cfg))
    if policy.gpu:
        import torch
        torch.cuda.synchronize(policy.device)
    return policy, sha_file(path), monotonic_ns() - started


def score_run(row):
    if row["delivered"]:
        return 1, -row["first_verified_ns"]
    return (0,)


def paired_rows(run, cfg, roots, output, policy, checkpoint, seeds, arms, *, tick_limit=None):
    results = []
    source = context(cfg)
    signature = digest([cfg["measurement"], checkpoint, seeds, arms, tick_limit, source["code_hash"], source["runner_hash"]])
    with Bridge() as bridge:
        for root_idx, root in enumerate(roots):
            for budget in cfg["budgets_ms"]:
                for seed_idx, seed in enumerate(seeds):
                    rotation = (root_idx + seed_idx + budget) % len(arms)
                    for arm in arms[rotation:] + arms[:rotation]:
                        path = output / f"{root['key']}-{budget}-{seed}-{arm}.json.gz"
                        if path.exists():
                            row = read(path)
                            if row["rerun_signature"] != signature or row["version"] != root["version"]:
                                raise ValueError(f"saved experiment row differs: {path.name}")
                        else:
                            row = dep.request(bridge, run / root["file"], arm, seed, budget, cfg,
                                              policy, tick_limit=tick_limit)
                            if row["version"] != root["version"]:
                                raise ValueError("request version differs from the split manifest")
                            row.update(root=root["key"], city=root.get("city"), batches=root.get("batches"),
                                       rerun_signature=signature, checkpoint=checkpoint if arm == "L" else None)
                            write(path, row)
                        results.append(row)
                        print(f"{root['key']} {budget} {seed} {arm} {int(row['delivered'])} "
                              f"unassigned={row['terminal']['unassigned']} elapsed_ms={row['elapsed_ns']/1e6:.1f}",
                              flush=True)
    return results


def rank_validation(rows, stage):
    learned = [r for r in rows if r["arm"] == "L"]
    ruled = {(r["root"], r["budget_ms"], r["seed"]): r for r in rows if r["arm"] == "R"}
    target = [r for r in learned if r["batches"] == 120]
    keys = [r for r in ruled.values() if r["batches"] == 120]
    return [sum(r["delivered"] for r in target),
            sum(score_run(r) > score_run(ruled[r["root"], r["budget_ms"], r["seed"]]) for r in target),
            sum(r["delivered"] for r in keys),
            sum(r["delivered"] for r in learned),
            -sum(r["terminal"]["unassigned"] for r in target),
            -sum((r["first_verified_ns"] or 0) for r in target), stage == "self"]


def validate(run, cfg, edition, device, model_dir, name, *, interval=None, tick_limit=None,
             target_only=False, bounded_repair=False):
    policy, sha, cold_ns = get_policy(run, cfg, edition, model_dir, device)
    chosen = {**cfg, "measurement": {**cfg["measurement"]}}
    if interval is not None:
        chosen["measurement"]["decision_interval"] = interval
    if bounded_repair:
        chosen["measurement"]["repair_eager_model"] = False
    split = read(run / "split.json")
    roots = split["groups"]["validation"]
    if tick_limit is not None:
        roots = [r for r in roots if r["batches"] == 32]
    elif target_only:
        roots = [r for r in roots if r["batches"] == 120]
    output = run / "validation" / name
    rows = paired_rows(run, chosen, roots, output / "rows", policy, sha, cfg["seeds"][:1],
                       ("R", "L"), tick_limit=tick_limit)
    record = {"rank": rank_validation(rows, edition), "edition": edition, "checkpoint_sha256": sha,
              "settings": chosen["measurement"], "cold_ns": cold_ns, "split_sha256": digest(split["groups"]["validation"]),
              "validation_rows": len(rows), "tick_limit": tick_limit, "target_only": target_only,
              "delivery": {f"{arm}-{budget}": [sum(r["delivered"] for r in selected), len(selected)]
                           for arm in ("R", "L") for budget in cfg["budgets_ms"]
                           if (selected := [r for r in rows if r["arm"] == arm and r["budget_ms"] == budget])}}
    write(output / "summary.json", record)
    return record


def freeze(run, cfg, validations):
    source = context(cfg)
    split = read(run / "split.json")
    results = [(name, read(run / "validation" / name / "summary.json")) for name in validations]
    expected = digest(split["groups"]["validation"])
    if any(row["split_sha256"] != expected or row["tick_limit"] is not None for _, row in results):
        raise ValueError("checkpoint selection requires complete validation requests")
    name, best = max(results, key=lambda pair: pair[1]["rank"])
    result = {"source": source, "config_sha256": digest(cfg), "validation": name, "considered": validations,
              "settings": best["settings"], "checkpoint": best["edition"], "checkpoint_sha256": best["checkpoint_sha256"],
              "versions": [dep.FEATURES, dep.ACTIONS, dep.FOLLOWUP],
              "split_sha256": digest(split), "validation_sha256": expected, "test_sha256": digest(split["groups"]["test"])}
    path = run / "frozen.json"
    if path.exists() and read(path) != result:
        raise ValueError("a different final experiment is already frozen")
    write(path, result)
    return result


def evaluate(run, cfg, device, model_dir):
    frozen = read(run / "frozen.json")
    split = read(run / "split.json")
    src = context(cfg)
    if (frozen["source"]["code_hash"] != src["code_hash"] or frozen["source"]["runner_hash"] != src["runner_hash"]
            or frozen["source"]["engine_hash"] != src["engine_hash"]
            or frozen["config_sha256"] != digest(cfg) or frozen["split_sha256"] != digest(split)):
        raise ValueError("final code, config or split differs from the frozen experiment")
    policy, sha, cold_ns = get_policy(run, cfg, frozen["checkpoint"], model_dir, device)
    if frozen["checkpoint_sha256"] != sha:
        raise ValueError("the frozen checkpoint changed")
    settings = {**cfg, "measurement": frozen["settings"]}
    paired_rows(run, settings, split["groups"]["test"], run / "test/rows", policy, sha, cfg["seeds"], ("N", "R", "L"))
    write(run / "test/worker.json", {"cold_ns": cold_ns, "checkpoint_sha256": sha, "expected_runs": 216})


def percentile(values, part):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    position = (len(values) - 1) * part
    below = int(position)
    return values[below] + (values[min(below + 1, len(values) - 1)] - values[below]) * (position - below)


def summarize(rows):
    budgets = sorted({r["budget_ms"] for r in rows})
    summary = {}
    for budget in budgets:
        section = {}
        summary[str(budget)] = section
        for arm in ("N", "R", "L"):
            pairs = [r for r in rows if r["budget_ms"] == budget and r["arm"] == arm]
            if not pairs:
                continue
            hits = [r for r in pairs if r["delivered"]]
            median = lambda values: percentile(values, .50)
            fields = {
                "first_candidate_ns": [r["first_candidate_ns"] for r in hits],
                "first_verified_ns": [r["first_verified_ns"] for r in hits],
                "elapsed_ns": [r["elapsed_ns"] for r in pairs],
                "unassigned": [r["terminal"]["unassigned"] for r in pairs],
                "other_hard": [sum(r["hard_other"].values()) for r in pairs],
                "host_cpu_ns": [r["cpu_ns"] + (r["worker_cpu_ns"] or 0) for r in pairs],
                "joint_menu_ns": [r["joint"].get("menu_ns") for r in pairs],
                "joint_placement_ns": [r["joint"].get("placement_ns") for r in pairs],
                "joint_trial_ns": [r["joint"].get("trial_ns") for r in pairs],
                "joint_propagation_ns": [r["joint"].get("propagation_ns") for r in pairs],
                "encoding_ns": [sum(r["metrics"].get(k, 0) for k in ("request_static_features_ns", "relations_ns")) for r in pairs],
                "qwen_ns": [r["metrics"].get("backbone_ns") for r in pairs],
                "gpu_ns": [sum(r["metrics"].get(k, 0) for k in ("relations_gpu_ns", "backbone_gpu_ns", "heads_gpu_ns")) for r in pairs],
                "native_ns": [r["terminal"].get("native", {}).get("engine_us", 0) * 1000 for r in pairs],
                "oracle_ns": [r["terminal"].get("oracle_ns") for r in pairs],
                "serialization_ns": [r["return_serialization_ns"] for r in pairs],
                "bridge_rpc_ns": [sum(item["rpc_ns"] for item in r["rpc"].values()) for r in pairs],
                "construction_ns": [max((t["ns"] for t in r["trail"]), default=0) for r in pairs],
            }
            section[arm] = {"n": len(pairs), "delivered": len(hits), "rate": len(hits) / len(pairs),
                            "timed_out": sum(r["timeout"] for r in pairs),
                            "oracle_ok": sum(r["terminal"]["oracle_ok"] for r in pairs),
                            "other_hard_histogram": dict(Counter(k for r in pairs for k in r["hard_other"])),
                            "medians": {k: median(v) for k, v in fields.items()},
                            "return_p95_ns": percentile(fields["elapsed_ns"], .95),
                            "max_gpu_bytes": max(r["memory"].get("gpu_peak_allocated_bytes", 0) for r in pairs),
                            "transactions": {field: sum(r["joint"].get(field, 0) for r in pairs)
                                             for field in ("committed", "repaired", "rejected", "retried", "trial_calls")}}
    paired = {}
    for root in sorted({r["root"] for r in rows}):
        for budget in budgets:
            by_seed = {}
            for seed in sorted({r["seed"] for r in rows if r["root"] == root and r["budget_ms"] == budget}):
                keyed = {r["arm"]: r for r in rows if r["root"] == root and r["budget_ms"] == budget and r["seed"] == seed}
                if "R" not in keyed or "L" not in keyed:
                    continue
                l, r = keyed["L"], keyed["R"]
                result = "L" if score_run(l) > score_run(r) else "R" if score_run(l) < score_run(r) else "tie"
                by_seed[str(seed)] = {"winner": result, "outcomes": {k: int(x["delivered"]) for k, x in keyed.items()},
                                      "unassigned": {k: x["terminal"]["unassigned"] for k, x in keyed.items()},
                                      "both_delivered": r["delivered"] and l["delivered"],
                                      "both_delivered_scores": {k: x["terminal"]["score"] for k, x in keyed.items()
                                                                if x["delivered"]} if l["delivered"] and r["delivered"] else {}}
            wins = Counter(r["winner"] for r in by_seed.values())
            paired[f"{root}/{budget}"] = {"seeds": by_seed, "wins": dict(wins),
                                         "shift_winner": "L" if wins["L"] > wins["R"] else "R" if wins["R"] > wins["L"] else "tie"}
    return {"budgets": summary, "paired": paired, "runs": len(rows)}


def report(run, mode="test"):
    rows = [read(p) for p in sorted((run / mode / "rows").glob("*.json.gz"))]
    if not rows:
        raise ValueError("no measurement rows")
    result = summarize(rows)
    output = run / mode / "report"
    write(output / "summary.json", result)
    columns = ("root", "city", "arm", "seed", "budget_ms", "delivered", "timeout", "unassigned", "hard",
               "other_hard", "medium_if_both_deliver", "soft_if_both_deliver", "first_candidate_ms",
               "first_verified_ms", "elapsed_ms", "joint_trials", "committed", "repair", "retried", "checkpoint")
    wins = {(r["root"], r["budget_ms"], r["seed"], r["arm"]): r["delivered"] for r in rows}
    with (output / "rows.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=columns)
        table.writeheader()
        for row in rows:
            key = row["root"], row["budget_ms"], row["seed"]
            both = wins.get((*key, "R")) and wins.get((*key, "L")) and row["delivered"]
            hard, medium, soft = row["terminal"]["score"]
            numbers = {k.removesuffix("_ns") + "_ms": row[k] / 1e6 if row[k] is not None else None
                       for k in ("first_candidate_ns", "first_verified_ns", "elapsed_ns")}
            table.writerow({**{k: row[k] for k in columns if k in row}, **numbers,
                            "unassigned": row["terminal"]["unassigned"], "hard": hard,
                            "other_hard": sum(row["hard_other"].values()),
                            "medium_if_both_deliver": medium if both else None, "soft_if_both_deliver": soft if both else None,
                            "joint_trials": row["joint"].get("trial_calls", 0), "committed": row["joint"].get("committed", 0),
                            "repair": row["joint"].get("repaired", 0), "retried": row["joint"].get("retried", 0)})
    example = paired_example(rows)
    if example is not None:
        write(output / "example.json", example)
    return result


def paired_example(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["root"], row["budget_ms"], row["seed"]][row["arm"]] = row
    candidates = []
    for key, arms in grouped.items():
        if not all(arm in arms and arms[arm]["trail"] for arm in ("R", "L")):
            continue
        r, l = arms["R"], arms["L"]
        a, b = r["trail"][0], l["trail"][0]
        if a["revision"] != 0 or b["revision"] != 0 or not b["logits"] or a["id"] == b["id"]:
            continue
        choices = {}
        for arm in ("R", "L"):
            row = arms[arm]
            first = row["trail"][0]
            choices[arm] = {"first": first, "first_few": row["trail"][1:5],
                            "handoff_unassigned": (row["terminal"].get("handoff") or {}).get("unassigned"),
                            "unassigned": row["terminal"]["unassigned"], "delivered": row["delivered"],
                            "qwen_ns": row["metrics"].get("backbone_ns", 0), "elapsed_ns": row["elapsed_ns"]}
        difference = abs(r["terminal"]["unassigned"] - l["terminal"]["unassigned"])
        candidates.append(((r["delivered"] != l["delivered"], difference),
                           {"root": key[0], "budget_ms": key[1], "seed": key[2], "choices": choices}))
    return max(candidates, key=lambda value: value[0])[1] if candidates else None


def probes(run, cfg, edition, model_dir, device):
    from scripts.historical_replay import policy_view
    from vrp2.episode import Episode
    from vrp2.model import Policy

    scene = read(run / "regression.json.gz")
    request, version = scene["frozen_request"], scene["version"]
    prior = read(ROOT / "configs/research.json")
    old = Policy(model_dir, prior["policy"], device).eval()
    with Bridge() as bridge:
        episode = Episode(bridge, {**scene, **policy_view(request)}, prior, cfg["seeds"][0], rounds=0)
        if old.gpu:
            import torch
            torch.cuda.reset_peak_memory_stats(old.device)
        started = monotonic_ns()
        dense = old.prepare(episode.scene, episode.static)
        prep_ns = monotonic_ns() - started
        metrics = defaultdict(int)
        old.context(dense, episode.context, "normal", metrics)
        dense_info = {"static_ns": prep_ns, "pairs": dense.nt ** 2,
                      "task_edge_bytes": dense.task_edges.numel() * dense.task_edges.element_size(), "timing": dict(metrics)}
        if old.gpu:
            dense_info["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(old.device)
        bridge.call("close")
    del old, dense
    policy, sha, _ = get_policy(run, cfg, edition, model_dir, device)
    with Bridge() as bridge:
        static = bridge.call("load_frozen", version=version, request=request)
        bridge.call("joint_begin", seed=cfg["seeds"][0])
        cutoff = monotonic_ns() + 2_000_000_000
        view = dep.menu(bridge, cutoff)
        state = {**view, "recent": None, "remaining_ns": 1_000_000_000, "phase": "construct"}
        start = monotonic_ns()
        case = policy.prepare(request, static)
        sparse = {"static_ns": monotonic_ns() - start, "sparse_edges": sum(map(len, case.edges))}
        metrics = defaultdict(int)
        policy.reset_memory()
        normal = policy.choose(case, state, metrics)
        ablated = policy.prepare(request, {**static, "precedences": []})
        changed = policy.choose(ablated, state, defaultdict(int))
        delta = max(abs(x - y) for x, y in zip(normal, changed))
        if delta <= 1e-5:
            raise RuntimeError("removing precedence inputs did not change candidate logits")
        sparse.update(timing=dict(metrics), memory=policy.memory(), precedence_logit_delta=delta,
                      logits_normal=normal, logits_without_precedence=changed, candidates=len(view["candidates"]))
        bridge.call("close")
    result = {"checkpoint_sha256": sha, "dense": dense_info, "sparse": sparse}
    write(run / "profile.json", result)
    return result


def retry_regression(run, cfg):
    from scripts.historical_replay import policy_view
    from vrp2.episode import Episode

    rows = []
    prior = read(ROOT / "configs/research.json")
    with Bridge() as bridge:
        for limit in cfg["budgets_ms"]:
            for seed in cfg["seeds"]:
                for retry in (False, True):
                    started = monotonic_ns()
                    scene = read(run / "regression.json.gz")
                    frozen, version = scene["frozen_request"], scene["version"]
                    scene.update(policy_view(frozen))
                    deadline = started + limit * 1_000_000
                    cutoff = started + limit * 250_000
                    bridge.reset_timing()
                    ep = Episode(bridge, scene, prior, seed, started=started, rule="scarce", rounds=0,
                                 deadline=cutoff + prior["measurement"]["reserve_ms"] * 1_000_000,
                                 retry_failures=retry)
                    while ep.ready():
                        ep.step()
                    _, final = dep.native(bridge, version, seed,
                                          deadline - cfg["measurement"]["reserve_ms"] * 1_000_000, "incumbent")
                    dep.encoded(final)
                    elapsed_ns = monotonic_ns() - started
                    rows.append({"budget_ms": limit, "seed": seed, "retry": retry,
                                 "delivered": final["deliverable"] and elapsed_ns <= deadline - started,
                                 "elapsed_ns": elapsed_ns, "instant_unassigned": ep.view["best_unassigned"],
                                 "reopened": ep.metrics["reopened_tasks"], "unassigned": final["unassigned"],
                                 "score": final["score"], "oracle_ok": final["oracle_ok"],
                                 "hard_other": dep.hard_breakdown(frozen["problem"]["weights"], final["constraints"]),
                                 "rpc": dict(bridge.timing)})
                    bridge.call("close")
    write(run / "retry-regression.json", rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", default="cuda")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--roads", type=Path, default=ENGINE / "corpus/city-industry-matrix/roads")
    for name in ("collect", "train", "validate"):
        command = commands.add_parser(name)
        command.add_argument("--edition", choices=("initial", "self", "focus"), default="initial")
        if name == "collect":
            command.add_argument("--sizes", nargs="+", type=int)
        elif name == "validate":
            command.add_argument("--name", required=True)
            command.add_argument("--interval", type=int)
            command.add_argument("--tick-limit", type=int)
            command.add_argument("--target-only", action="store_true")
            command.add_argument("--bounded-repair", action="store_true")
    freezing = commands.add_parser("freeze")
    freezing.add_argument("validations", nargs="+")
    commands.add_parser("evaluate")
    probe = commands.add_parser("probe")
    probe.add_argument("--edition", choices=("initial", "self", "focus"), default="self")
    commands.add_parser("retry-regression")
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--group", default="test")
    args = parser.parse_args()
    cfg = read(args.config)
    run, cmd = args.run, args.command
    if cmd == "prepare":
        generate(run, cfg, args.roads)
    elif cmd == "collect":
        collect(run, cfg, args.edition, args.model_dir, args.device, args.sizes)
    elif cmd == "train":
        train(run, cfg, args.edition, args.model_dir, args.device)
    elif cmd == "validate":
        print(validate(run, cfg, args.edition, args.device, args.model_dir, args.name,
                       interval=args.interval, tick_limit=args.tick_limit, target_only=args.target_only,
                       bounded_repair=args.bounded_repair), flush=True)
    elif cmd == "freeze":
        print(freeze(run, cfg, args.validations)["checkpoint"], flush=True)
    elif cmd == "evaluate":
        evaluate(run, cfg, args.device, args.model_dir)
    elif cmd == "probe":
        record = probes(run, cfg, args.edition, args.model_dir, args.device)
        print(f"precedence-logit delta={record['sparse']['precedence_logit_delta']:.6f}", flush=True)
    elif cmd == "retry-regression":
        print(f"retry regression rows={retry_regression(run, cfg)}", flush=True)
    else:
        print(report(run, args.group)["budgets"], flush=True)


if __name__ == "__main__":
    main()
