"""冻结先前模型，比较原生 Candidate 的三种起点。"""

import argparse
import hashlib
import os
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import monotonic_ns, process_time_ns

from vrp2.bridge import Bridge
from vrp2.episode import Episode
from vrp2.io import ENGINE, ENGINE_REVISION, MODEL, REVISION, ROOT, digest, files_digest, read, write
from vrp2.report import export_rows, median, metrics, nanfmt, paired, plots
from vrp2.scenes import generate, open_scene

METHODS = ("native", "rule", "learned")
LABELS = {"native": "原生默认", "rule": "规则初解", "learned": "学习初解"}


def request(bridge, cfg, scene_path, method, seed, budget_s, model=None, rule="random", *, repair=None):
    import torch

    from vrp2.evaluation import memory

    learned = method == "learned"
    if repair is not None and (not learned or repair not in ("rule", "learned")):
        raise ValueError("the paired repair comparison requires a learned initial solution")
    if learned and model.gpu:
        torch.cuda.reset_peak_memory_stats()
    bridge.reset_timing()
    worker_start = bridge.cpu_ns
    py_start = process_time_ns()
    started = monotonic_ns()
    time_limit = round(budget_s * 1e9)
    deadline = started + time_limit
    scene = read(scene_path)
    projection = monotonic_ns() - started

    warm, actions, contexts = None, None, None
    if method == "native":
        open_scene(bridge, scene)
    else:
        mode = "D" if repair == "learned" else "B" if learned else "A"
        episode = Episode(bridge, scene, cfg, seed, mode, model,
                          started=started, deadline=deadline, rule=rule, rounds=int(repair is not None))
        warm = episode.run()
        actions, contexts = episode.trace, episode.context_refs

    handoff = monotonic_ns()
    reserve_ns = cfg["measurement"]["reserve_ms"] * 1_000_000
    remaining_us = max(0, (deadline - handoff - reserve_ns) // 1000)
    terminal = bridge.call("native", version=scene["version"], seed=seed, us=remaining_us, from_incumbent=warm is not None)
    history = terminal.pop("history")
    if warm is not None and any(history[0][key] != warm["terminal"][key] for key in ("score", "unassigned")):
        raise RuntimeError("native did not receive the verified construction incumbent")
    for event in history:
        event["ns"] = handoff - started + event.pop("search_us") * 1000
    if scene.get("native_history_certified", True):
        first = [event["ns"] for event in history if event["deliverable"]]
    else:
        # 未被权重覆盖的物理约束没有早期解可复核。终局路线和原起点均有独立证明。
        first = [event["ns"] for event in history if terminal["deliverable"] and event["score"] == terminal["score"]]
        if warm is None and scene.get("initial_deliverable"):
            first.append(history[0]["ns"])
    if warm is not None and warm["first_ns"] is not None:
        first.append(warm["first_ns"])
    bridge.call("close")
    elapsed = monotonic_ns() - started
    py_ns = process_time_ns() - py_start
    rust_ns = None if worker_start is None else bridge.cpu_ns - worker_start
    warm_metrics = warm["metrics"] if warm else {}
    peak = torch.cuda.max_memory_allocated() if learned and model.gpu else 0
    row = {"group": scene["group"], "version": scene["version"], "family": scene["parameters"]["family"],
           "method": method, "seed": seed, "budget_s": budget_s, "file_projection_ns": projection,
           "elapsed_ns": elapsed, "over_ns": max(0, elapsed - time_limit), "python_cpu_ns": py_ns, "worker_cpu_ns": rust_ns,
           "initial": warm["initial"] if warm else None, "warm_seed": warm["terminal"] if warm else None,
           "handoff_ns": handoff - started, "remaining_us": remaining_us, "first_ns": min(first, default=None),
           "policy_committed": sum(a["status"] == "committed" for a in actions) if actions else 0,
           "terminal": terminal, "history": (warm["history"] if warm else []) + history,
           "termination": terminal["native"]["stop_reason"], "rounds": None, "metrics": warm_metrics,
           "gpu_stream_ns": sum(v for k, v in warm_metrics.items() if k.endswith("_gpu_ns")),
           "gpu_peak_allocated_bytes": peak, "process_memory": {"supervisor": memory(os.getpid()), "worker": memory(bridge.process.pid)},
           "timing": dict(bridge.timing), "deliverable_on_time": terminal["deliverable"] and elapsed <= time_limit}
    if repair is not None:
        row["repair_policy"] = repair
        row["rounds"] = warm["rounds"]
    return {"row": row, "construction_actions": actions, "contexts": contexts, "rule": rule if method == "rule" else None}


def prepare(run, config, prior):
    saved = run / "config.json"
    if saved.exists() and read(saved) != config:
        raise ValueError("warm-start run already has a different configuration")
    write(saved, config)
    split = generate(run, {"seed": config["scene_seed"], "tasks": config["tasks"], "splits": config["splits"]})
    old = read(prior / "split.json")
    prior_seeds = {row["seed"] for groups in old["groups"].values() for row in groups}
    current_seeds = {row["seed"] for groups in split["groups"].values() for row in groups}
    if prior_seeds & current_seeds:
        raise ValueError("follow-up instances overlap with the first experiment")
    print(f"generated {len(current_seeds)} independent roots with audited witnesses/shortages", flush=True)
    return split


def rule_validation(run, bridge, cfg, config, groups):
    path = run / "validation" / "rule-selection.json"
    if path.exists():
        return read(path)
    budget, seed = min(config["budgets_s"]), config["seeds"][0]
    rules = config["rule_candidates"]
    rows = {rule: [] for rule in rules}
    ranks_by_shift = {rule: defaultdict(list) for rule in rules}
    hits_by_shift = {rule: defaultdict(list) for rule in rules}
    for group in groups:
        shift = group.get("shift", group["key"])
        scores = {}
        order = rules.copy()
        random.Random(group["seed"] + seed).shuffle(order)
        for rule in order:
            artifact = request(bridge, cfg, run / group["file"], "rule", seed, budget, rule=rule)
            row = artifact["row"]
            rows[rule].append(row)
            hits_by_shift[rule][shift].append(row["deliverable_on_time"])
            scores[rule] = row["terminal"]["score"]
            write(run / "validation" / "rules" / f"{group['key']}-{rule}.json.gz", artifact)
        ranks = bridge.call("rank", scores=[scores[rule] for rule in rules])
        for rule, rank in zip(rules, ranks):
            ranks_by_shift[rule][shift].append(rank)
    overview = {rule: {"timely": sum(row["deliverable_on_time"] for row in rows[rule]),
                       "shift_hit_rate": mean(map(mean, hits_by_shift[rule].values())),
                       "rank_sum": sum(sum(ranks) for ranks in ranks_by_shift[rule].values()),
                       "mean_shift_rank": mean(map(mean, ranks_by_shift[rule].values())),
                       "handoff_ms": median(row["handoff_ns"] / 1e6 for row in rows[rule])} for rule in rules}
    chosen = min(rules, key=lambda rule: (-overview[rule]["shift_hit_rate"], overview[rule]["mean_shift_rank"],
                                          overview[rule]["handoff_ms"], rule))
    selected = {"rule": chosen, "budget_s": budget, "seed": seed, "instances": len(groups),
                "independent_groups": len(ranks_by_shift[chosen]), "candidates": overview}
    write(path, selected)
    print(f"validation rule selection: {selected}", flush=True)
    return selected


def evaluate(run, config, prior, model_dir, prepared=False):
    from vrp2.evaluation import hardware, load_selected

    cfg = read(prior / "config.json")
    split = read(run / "split.json") if prepared else prepare(run, config, prior)
    historical = split.get("scope") == "historical_frozen_snapshot"
    if prepared:
        if not historical or read(run / "config.json") != config:
            raise ValueError("prepared historical cohort and configuration differ")
        seen = set()
        for cohort in ("validation", "test"):
            shifts = {row["shift"] for row in split["groups"][cohort]}
            if shifts & seen or not shifts:
                raise ValueError("historical shift groups cross validation and holdout")
            seen.update(shifts)
            for row in split["groups"][cohort]:
                if digest(read(run / row["file"])) != row["sha256"] or not row["oracle_equivalent"]:
                    raise ValueError("prepared historical input fingerprint or oracle proof mismatch")
    model, checkpoint, cold_load_ns, source = load_selected(prior, cfg, model_dir, "cuda")
    groups = split["groups"]["validation"]
    seed, budget = config["seeds"][0], min(config["budgets_s"])
    protocol = run / "frozen.json"
    with Bridge() as bridge:
        cold = request(bridge, cfg, run / groups[0]["file"], "learned", seed, budget, model)
        if not (run / "validation" / "cold.json").exists():
            write(run / "validation" / "cold.json", cold | {"model_load_ns": cold_load_ns})
        selection = rule_validation(run, bridge, cfg, config, groups)
        with Path(__file__).open("rb") as stream:
            raw = stream.read().replace(b"\r\n", b"\n")
        manifest = {"config": config, "rule_selection": selection, "model": MODEL, "revision": REVISION,
                    "checkpoint": checkpoint["sha256"], "engine_revision": ENGINE_REVISION,
                    "source": source, "experiment_code_sha256": hashlib.sha256(raw).hexdigest(), "dataset_hash": digest(split),
                    "prior_dataset_hash": digest(read(prior / "split.json")), "clock_reserve_ms": cfg["measurement"]["reserve_ms"],
                    "checkpoint_config_hash": digest(cfg), "hardware": hardware(model), "scope": split.get("scope", "frozen_snapshot"),
                    "native_options": {"strategy": "Candidate", "threads": 1, "unimproved_limit": None}, "methods": list(METHODS)}
        if historical:
            compiler_inputs = [*ENGINE.glob("crates/vrp-model/src/*.rs"), *ENGINE.glob("crates/vrp-proto/*.rs"),
                               *ENGINE.glob("crates/vrp-proto/src/*.rs"), *ENGINE.glob("proto/**/*.proto")]
            manifest["compiler_hash"] = files_digest(ENGINE, compiler_inputs)
        if protocol.exists() and read(protocol) != manifest:
            raise ValueError("source, environment or frozen warm-start protocol changed")
        write(protocol, manifest)
        for group in split["groups"]["protected"]:
            case = read(run / group["file"])
            for method in METHODS:
                path = run / "protected" / f"{group['key']}-{method}.json.gz"
                result = read(path) if path.exists() else request(bridge, cfg, run / group["file"], method, seed, budget,
                                                                  model, selection["rule"])
                solutions = [result["row"]["terminal"], result["row"]["warm_seed"]]
                for answer in solutions:
                    if answer is None:
                        continue
                    for route in case["execution"]["routes"]:
                        if answer["routes"][route["agent"]][:len(route["prefix"])] != route["prefix"]:
                            raise RuntimeError("protected prefix changed across native handoff")
                if not path.exists():
                    write(path, result)
        if split["groups"]["protected"]:
            print(f"protected smoke: {len(split['groups']['protected']) * len(METHODS)} verified requests", flush=True)
        holdout = split["groups"]["test"]
        for i, group in enumerate(holdout, 1):
            for seed in config["seeds"]:
                for budget in config["budgets_s"]:
                    order = list(METHODS)
                    random.Random(group["seed"] + seed + round(budget * 1000)).shuffle(order)
                    for method in order:
                        path = run / "rows" / f"{group['key']}-{seed}-{budget:g}-{method}.json.gz"
                        if not path.exists():
                            write(path, request(bridge, cfg, run / group["file"], method, seed, budget, model, selection["rule"]))
            print(f"warm-start holdout: {i}/{len(holdout)} complete", flush=True)
    report(run)


def markdown(summary):
    historical = summary["scope"] == "historical_frozen_snapshot"
    title = "历史冻结快照热启动回放" if historical else "原生 Candidate 初解热启动对照"
    population = f"{summary['instances']} 个留出实例" + (f"，覆盖 {summary['shift_groups']} 个独立班次组" if historical else "")
    lines = [f"# {title}", "",
             f"{population}，共 {summary['requests']} 次完整请求。规则初解在验证集选用 `{summary['rule_selection']['rule']}`。",
             "两种热启动均在常驻引擎内交接初解，原生求解使用各自剩余时间。", "",
             f"| 时限 | 方法 | 按时交付 | 平均未派 | 初解未派中位 | {'首次可证达标' if historical else '首次达标'}中位 ms | 返回 P95 ms | 超时 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for budget, methods in summary["budgets"].items():
        for method in METHODS:
            m = methods[method]
            lines.append(f"| {budget} s | {LABELS[method]} | {m['timely']}/{m['requests']} | {m['unassigned_mean']:.2f} | "
                         f"{nanfmt(m['initial_unassigned'], 1)} | {nanfmt(m['first_ms'], 1)} | {m['p95_ms']:.2f} | {m['timeouts']} |")
    explanation = ("首达标中位数基于可证命中的请求。物理边界由 hard 覆盖的场景使用原生事件，其余采用可证明的时刻上界。"
                   " 交付率差先在班次组内平均，区间按班次组重采样。" if historical
                   else "首次达标中位数基于命中请求。曲线包含首次得到完整方案的事件，按时交付还要求在截止前返回独立全量复核结果。")
    lines += ["", explanation,
              "", "| 时限 | 方法对照 | 实例分数胜/平/负 | 按时交付率差和 95% 区间，百分点 |",
              "| --- | --- | --- | --- |"]
    for budget, pairs_ in summary["pairs"].items():
        for key in ("rule/native", "learned/native", "learned/rule"):
            a, b = key.split("/")
            m = pairs_["comparisons"][key]
            lo, hi = [v * 100 for v in m["timely_rate_interval"]]
            lines.append(f"| {budget} s | {LABELS[a]} 对 {LABELS[b]} | {m['win']}/{m['tie']}/{m['loss']} | "
                         f"{m['timely_rate_difference'] * 100:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    lines += ["", "| 时限 | 方法 | 到原生入口 P50 ms | 原生引擎 P50 ms | GPU 流 P50 ms | 最大超出 ms |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    for budget, methods in summary["budgets"].items():
        for method in METHODS:
            m = methods[method]
            lines.append(f"| {budget} s | {LABELS[method]} | {m['handoff_ms']:.2f} | {m['native_ms']:.2f} | "
                         f"{m['gpu_ms']:.2f} | {m['max_over_ms']:.2f} |")
    lines += ["", "[逐请求结果](requests.csv) · [完整汇总](summary.json) · [质量曲线](quality-over-time.svg)", ""]
    return "\n".join(lines)


def report(run):
    config, frozen = read(run / "config.json"), read(run / "frozen.json")
    groups = read(run / "split.json")["groups"]["test"]
    rows = [read(path)["row"] for path in sorted((run / "rows").glob("*.json.gz"))]
    expected = {(g["key"], s, b, m) for g in groups for s in config["seeds"] for b in config["budgets_s"] for m in METHODS}
    observed = {(r["group"], r["seed"], r["budget_s"], r["method"]) for r in rows}
    if observed != expected or len(rows) != len(expected) or any(not r["terminal"]["oracle_ok"] for r in rows):
        raise ValueError("incomplete warm-start comparison or final score verification failure")
    cold = read(run / "validation" / "cold.json")
    clusters = {group["key"]: group["shift"] for group in groups} if frozen["scope"] == "historical_frozen_snapshot" else None
    summary = {"instances": len(groups), "requests": len(rows), "rule_selection": frozen["rule_selection"],
               "scope": frozen["scope"], "shift_groups": len(set(clusters.values())) if clusters is not None else len(groups),
               "checkpoint": frozen["checkpoint"], "budgets": {}, "pairs": {},
               "cold": {"model_load_s": cold["model_load_ns"] / 1e9, "first_request_s": cold["row"]["elapsed_ns"] / 1e9}}
    with Bridge() as bridge:
        for budget in config["budgets_s"]:
            subset = [row for row in rows if row["budget_s"] == budget]
            cohorts = {}
            for method in METHODS:
                cohort = [row for row in subset if row["method"] == method]
                cohorts[method] = metrics(cohort) | {
                    "handoff_ms": median(row["handoff_ns"] / 1e6 for row in cohort),
                    "native_ms": median(row["terminal"]["native"]["engine_us"] / 1000 for row in cohort),
                    "handoff_unassigned": median(row["warm_seed"]["unassigned"] for row in cohort if row["warm_seed"]),
                    "policy_inserted_requests": sum(row.get("policy_committed", 0) > 0 for row in cohort),
                    "positive_search_allowance": sum(row["remaining_us"] > 0 for row in cohort),
                    "hit_by_ms": {str(ms): sum(row["first_ns"] is not None and row["first_ns"] <= ms * 1e6 for row in cohort)
                                  for ms in (100, 250, 500)},
                }
            summary["budgets"][str(budget)] = cohorts
            summary["pairs"][str(budget)] = paired(subset, budget, bridge, METHODS, ("native", "rule"), bootstrap=5000, clusters=clusters)
    output = run / "report"
    output.mkdir(parents=True, exist_ok=True)
    export_rows(output, rows)
    plots(output, rows, groups, config["budgets_s"], METHODS)
    write(output / "summary.json", summary)
    (output / "report.md").write_text(markdown(summary), encoding="utf-8")
    print(f"reported {len(rows)} complete warm-start requests to {output}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/native-warmstart.json")
    parser.add_argument("--prior-run", type=Path, default=ROOT / "runs/first-research")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent / "models" / f"qwen-{REVISION}")
    parser.add_argument("--prepared", action="store_true", help="use a prepared historical replay cohort")
    parser.add_argument("action", choices=("run", "report"))
    args = parser.parse_args()
    run = args.run.resolve()
    if args.action == "report":
        report(run)
    else:
        evaluate(run, read(args.config), args.prior_run.resolve(), args.model_dir.resolve(), args.prepared)


if __name__ == "__main__":
    main()
