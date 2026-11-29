"""按实例汇总配对试验，输出逐请求表和按时间变化的业务指标。"""

import csv
import random
import statistics as stat
from collections import defaultdict

from .bridge import Bridge
from .io import read, write

METHODS = ("A", "B", "C", "D", "native")


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    point = (len(values) - 1) * q
    i = int(point)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (point - i)


def median(values):
    values = list(values)
    return stat.median(values) if values else None


def nanfmt(value, digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def read_split(run, cfg, split):
    groups = read(run / "split.json")["groups"][split]
    path = run / "evaluation" / split
    if not (path / "frozen.json").exists():
        return [], groups
    rows = [read(f)["row"] for f in sorted((path / "rows").glob("*.json.gz"))]
    observed = {(r["group"], r["method"], r["seed"], r["budget_s"]) for r in rows}
    expected = {(g["key"], m, s, b) for g in groups for m in METHODS for s in cfg["measurement"]["seeds"]
                for b in cfg["measurement"]["budgets_s"]}
    if observed != expected or len(observed) != len(rows):
        raise ValueError(f"incomplete {split} run: {len(observed)} of {len(expected)} requests")
    return rows, groups


def metrics(rows):
    first = [r["first_ns"] / 1e6 for r in rows if r["first_ns"] is not None and r["first_ns"] <= r["budget_s"] * 1e9]
    initial = [r["initial"] for r in rows if r["initial"] is not None]
    omitted = [r["terminal"]["unassigned"] for r in rows]
    costs = [r["elapsed_ns"] / 1e6 for r in rows]
    keys = ("backbone", "heads", "relations")
    return {
        "requests": len(rows), "timely": sum(r["deliverable_on_time"] for r in rows),
        "feasible_complete": sum(r["terminal"]["deliverable"] for r in rows),
        "oracle_failures": sum(not r["terminal"]["oracle_ok"] for r in rows),
        "initial_complete": len(initial), "initial_ms": median(r["ns"] / 1e6 for r in initial),
        "initial_unassigned": median(r["unassigned"] for r in initial),
        "initial_score_mean": [stat.mean(column) for column in zip(*(r["score"] for r in initial))] if initial else None,
        "first_ms": median(first), "first_hits": len(first),
        "timeouts": sum(r["over_ns"] > 0 for r in rows), "max_over_ms": max(r["over_ns"] for r in rows) / 1e6,
        "termination_counts": dict((k, sum(r["termination"] == k for r in rows)) for k in sorted({r["termination"] for r in rows})),
        "unassigned_mean": stat.mean(omitted), "unassigned_p95": percentile(omitted, .95),
        "score_mean": [stat.mean(column) for column in zip(*(r["terminal"]["score"] for r in rows))],
        "travel_m_median": median(r["terminal"]["travel_m"] for r in rows),
        "travel_s_median": median(r["terminal"]["travel_s"] for r in rows),
        "constraints": {k: stat.mean(r["terminal"]["constraints"][k] for r in rows)
                        for k in rows[0]["terminal"]["constraints"]},
        "p50_ms": median(costs), "p95_ms": percentile(costs, .95),
        "cpu_ms": median((r["python_cpu_ns"] + (r["worker_cpu_ns"] or 0)) / 1e6 for r in rows),
        "gpu_ms": median(r["gpu_stream_ns"] / 1e6 for r in rows),
        "gpu_peak_mib": max(r["gpu_peak_allocated_bytes"] for r in rows) / 2**20,
        "worker_peak_mib": max(r["process_memory"]["worker"].get("VmHWM", 0) for r in rows) / 2**20,
        "supervisor_peak_mib": max(r["process_memory"]["supervisor"].get("VmHWM", 0) for r in rows) / 2**20,
        "worker_ms": median(sum(t["worker_ns"] for t in r["timing"].values()) / 1e6 for r in rows),
        "rpc_overhead_ms": median(sum(t["rpc_ns"] - t["worker_ns"] for t in r["timing"].values()) / 1e6 for r in rows),
        "candidate_ms": median(r["timing"].get("slots", {}).get("worker_ns", 0) / 1e6 for r in rows),
        "verification_ms": median(r["timing"].get("finish", {}).get("worker_ns", 0) / 1e6 for r in rows),
        "engine_ticks": median(r["terminal"].get("ticks", r["terminal"].get("native", {}).get("evaluated", 0)) for r in rows),
        "rounds": median(r["rounds"] for r in rows if r["rounds"] is not None),
        **{f"{k}_ms": median(r["metrics"].get(f"{k}_ns", 0) / 1e6 for r in rows) for k in keys},
        **{f"{k}_calls": median(r["metrics"].get(f"{k}_calls", 0) for r in rows) for k in ("backbone", "head")},
    }


def paired(rows, budget, bridge, methods=METHODS, baselines=("A", "native"), bootstrap=1200, clusters=None):
    group = defaultdict(lambda: defaultdict(list))
    for row in rows:
        group[row["group"]][row["method"]].append(row)
    cases = []
    for name, cohorts in sorted(group.items()):
        representative, rates, unassigned = {}, {}, {}
        for method in methods:
            values = cohorts[method]
            scores = [r["terminal"]["score"] for r in values]
            ranks = bridge.call("rank", scores=scores)
            scores = [s for r, s in sorted(zip(ranks, scores))]
            representative[method] = scores[len(scores) // 2]
            rates[method] = stat.mean(r["deliverable_on_time"] for r in values)
            unassigned[method] = stat.mean(r["terminal"]["unassigned"] for r in values)
        ranks = dict(zip(methods, bridge.call("rank", scores=[representative[k] for k in methods])))
        cases.append({"group": name, "family": cohorts[methods[0]][0]["family"], "median_scores": representative,
                      "deliverable_rates": rates, "unassigned": unassigned, "ranks": ranks})
    comparisons = {}
    for baseline in baselines:
        for method in methods:
            if method == baseline:
                continue
            grouped = defaultdict(list)
            for case in cases:
                group = clusters[case["group"]] if clusters is not None else case["group"]
                grouped[group].append((case["deliverable_rates"][method] - case["deliverable_rates"][baseline],
                                       case["unassigned"][method] - case["unassigned"][baseline]))
            values = [stat.mean(x[0] for x in group) for group in grouped.values()]
            rng = random.Random(4860 + round(budget * 1000))
            boot = [stat.mean(rng.choices(values, k=len(values))) for _ in range(bootstrap)]
            differences = [r["ranks"][method] - r["ranks"][baseline] for r in cases]
            comparisons[f"{method}/{baseline}"] = {
                "win": sum(x < 0 for x in differences), "tie": differences.count(0), "loss": sum(x > 0 for x in differences),
                "timely_rate_difference": stat.mean(values), "timely_rate_interval": [percentile(boot, .025), percentile(boot, .975)],
                "unassigned_difference": stat.mean(stat.mean(x[1] for x in group) for group in grouped.values()),
                "independent_groups": len(grouped),
            }
    return {"comparisons": comparisons, "instances": cases}


def plots(output, rows, groups, budgets, methods=METHODS):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, len(budgets), figsize=(5.7 * len(budgets), 6.8), squeeze=False, layout="constrained")
    sizes = {g["key"]: g["tasks"] for g in groups}
    series = []
    for col, budget in enumerate(budgets):
        upper, lower = axes[:, col]
        times = [budget * i / 60 for i in range(61)]
        for method in methods:
            related = [r for r in rows if r["method"] == method and r["budget_s"] == budget]
            completion, omitted = [], []
            for t in times:
                ns = t * 1e9
                completion.append(stat.mean(r["first_ns"] is not None and r["first_ns"] <= ns for r in related))
                missed = []
                for row in related:
                    eligible = [h["unassigned"] for h in row["history"] if h["ns"] <= ns]
                    missed.append(eligible[-1] if eligible else sizes[row["group"]])
                omitted.append(stat.mean(missed))
                series.append({"budget_s": budget, "time_s": t, "method": method, "complete_share": completion[-1],
                               "mean_unassigned": omitted[-1]})
            upper.plot(times, completion, label=method)
            lower.plot(times, omitted, label=method)
        upper.set_title(f"Total request limit {budget:g} s")
        upper.set_ylabel("Share with a full feasible plan")
        lower.set_ylabel("Mean unassigned work orders")
        for axes_ in (upper, lower):
            axes_.set_xlabel("End-to-end elapsed seconds")
            axes_.grid(alpha=.22)
        lower.legend()
    figure.savefig(output / "quality-over-time.svg", metadata={"Date": None})
    figure.savefig(output / "quality-over-time.png", dpi=150)
    plt.close(figure)
    with (output / "quality-over-time.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(series[0]))
        writer.writeheader()
        writer.writerows(series)


def export_rows(output, rows):
    flat = []
    for r in rows:
        final = r["terminal"]
        i = r["initial"]
        flat.append({"group": r["group"], "family": r["family"], "method": r["method"], "seed": r["seed"], "budget_s": r["budget_s"],
                     "hard": final["score"][0], "medium": final["score"][1], "soft": final["score"][2],
                     "unassigned": final["unassigned"], "timely": r["deliverable_on_time"], "oracle_ok": final["oracle_ok"],
                     "initial_hard": i["score"][0] if i else None, "initial_medium": i["score"][1] if i else None,
                     "initial_soft": i["score"][2] if i else None, "initial_unassigned": i["unassigned"] if i else None,
                     "initial_ns": i["ns"] if i else None, "first_ns": r["first_ns"], "elapsed_ns": r["elapsed_ns"],
                     "over_ns": r["over_ns"], "termination": r["termination"], "travel_m": final["travel_m"],
                     "cpu_ns": r["python_cpu_ns"] + (r["worker_cpu_ns"] or 0), "gpu_stream_ns": r["gpu_stream_ns"],
                     "gpu_peak_allocated_bytes": r["gpu_peak_allocated_bytes"], "rounds": r["rounds"]})
    with (output / "requests.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def markdown(summary, cfg):
    budgets = cfg["measurement"]["budgets_s"]
    test = summary["test"]
    lines = ["# 首轮学习式构造与搜索实验", "", f"主评测覆盖 {test['instances']} 个独立冻结实例，每实例 {len(cfg['measurement']['seeds'])} 个配对种子。"
             f" 交付条件为全部工单已分配、hard 等于零，并通过独立全量评分和执行边界检查。选中 `{summary['selected']['stage']}` 检查点。", "",
             "## 完整在线时限", "", "| 时限 | 方法 | 按时交付 | 未派均值 | 未派 P95 | 初解中位 ms | 首次达标中位 ms | 超时 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for budget in budgets:
        for method, m in test["metrics"][str(budget)].items():
            lines.append(f"| {budget:g} s | {method} | {m['timely']}/{m['requests']} | {m['unassigned_mean']:.2f} | "
                         f"{m['unassigned_p95']:.1f} | {nanfmt(m['initial_ms'])} | {nanfmt(m['first_ms'])} | {m['timeouts']} |")
    lines += ["", "首次达标中位数仅使用实际命中请求，分母与原始评分见汇总 JSON。原生监视器提供最佳分数事件，构造结束时间在原生接口中没有单独观测点。",
              "", "| 时限 | 方法 | 终局 hard / medium / soft 均值 | 初解 hard / medium / soft 均值 |",
              "| --- | --- | --- | --- |"]
    for budget in budgets:
        for method, m in test["metrics"][str(budget)].items():
            terminal = " / ".join(f"{x:.1f}" for x in m["score_mean"])
            initial = " / ".join(f"{x:.1f}" for x in m["initial_score_mean"]) if m["initial_score_mean"] else "—"
            lines.append(f"| {budget:g} s | {method} | {terminal} | {initial} |")
    lines += ["", "## 实例配对", "", "对每个实例先取三个种子的词典序中位分数，再按实例比较。达标率区间按完整实例重采样。", "",
              "| 时限 | 对比 | 胜 / 平 / 负 | 达标率差，百分点 |",
              "| --- | --- | --- | --- |"]
    for budget in budgets:
        for key, m in test["pairs"][str(budget)]["comparisons"].items():
            low, high = [x * 100 for x in m["timely_rate_interval"]]
            lines.append(f"| {budget:g} s | {key} | {m['win']} / {m['tie']} / {m['loss']} | "
                         f"{m['timely_rate_difference'] * 100:+.1f} [{low:+.1f}, {high:+.1f}] |")
    lines += ["", "## 在线资源", "", "| 时限 | 方法 | 实际 P50 / P95 ms | CPU ms | GPU 流 ms | Qwen ms | 决策头 ms | Rust ms | 试评估 ms | 桥接额外 ms | 峰值显存 MiB |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for budget in budgets:
        for method, m in test["metrics"][str(budget)].items():
            lines.append(f"| {budget:g} s | {method} | {m['p50_ms']:.1f} / {m['p95_ms']:.1f} | {m['cpu_ms']:.1f} | "
                         f"{m['gpu_ms']:.1f} | {m['backbone_ms']:.1f} | {m['heads_ms']:.1f} | {m['worker_ms']:.1f} | "
                         f"{m['candidate_ms']:.1f} | {m['rpc_overhead_ms']:.1f} | {m['gpu_peak_mib']:.0f} |")
    cold = summary["cold"]
    lines += ["", f"冷启动一次模型装载 {cold['model_load_s']:.2f} s，随后首请求 {cold['first_request_s']:.3f} s。"
              " GPU 流计时来自 CUDA event，包含计时范围内的流等待。CPU 累加 Python 与 worker 的进程 CPU 时间。"
              " 进程峰值内存为评测进程的累计峰值，模型在同一评测进程驻留。", "",
              "## 离线训练", "", "| 阶段 | 标签组 | 有差异标签组 | 采集墙钟 s | 优化器更新 | 训练循环 s | 峰值显存 MiB |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, entry in summary["training"].items():
        label, train = entry["labels"], entry["train"]
        lines.append(f"| {k} | {label['labels']} | {label['non_ties']} | {label['wall_s']:.2f} | {train['updates']} | "
                     f"{train['elapsed_s']:.2f} | {train['gpu_peak_bytes'] / 2**20:.0f} |")
    lines += ["", "## D 组未派差距个案", "", "| 实例 | 场景族 | A 平均未派 | D 平均未派 | 原生平均未派 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for case in summary["examples"]:
        m = case["unassigned"]
        lines.append(f"| {case['group']} | {case['family']} | {m['A']:.1f} | {m['D']:.1f} | {m['native']:.1f} |")
    if "protected" in summary:
        lines += ["", "## 冻结执行边界用例", "", f"另有 {summary['protected']['instances']} 个含已有路线、固定归属和锁定前缀的实例。"
                  " 行为与 oracle 复核见汇总与逐请求记录。"]
    lines += ["", "[逐请求记录](requests.csv) · [完整汇总](summary.json) · [随时间变化曲线](quality-over-time.svg)", ""]
    return "\n".join(lines)


def report(run, cfg):
    output = run / "report"
    output.mkdir(parents=True, exist_ok=True)
    budgets = cfg["measurement"]["budgets_s"]
    cold = read(run / "validation" / "timing.json")
    summary = {"selected": read(run / "selected.json"), "cold": {"model_load_s": cold["model_load_ns"] / 1e9,
               "first_request_s": cold["cold_first_request"]["elapsed_ns"] / 1e9}, "training": {}}
    for name in ["initial", *(f"self{i + 1}" for i in range(cfg["training"]["self_rounds"]))]:
        label = read(run / "labels" / name / "summary.json")
        train = read(run / "training" / f"{name}.json")
        summary["training"][name] = {"labels": {k: v for k, v in label.items() if k != "rows"},
                                      "train": {k: v for k, v in train.items() if k != "events"}}
    all_rows = []
    with Bridge() as bridge:
        for split in ("test", "protected"):
            rows, groups = read_split(run, cfg, split)
            if not rows and split == "protected":
                continue
            if not rows:
                raise ValueError("test evaluation missing")
            summary[split] = {"instances": len(groups), "metrics": {}, "pairs": {}}
            for budget in budgets:
                related = [r for r in rows if r["budget_s"] == budget]
                summary[split]["metrics"][str(budget)] = {m: metrics([r for r in related if r["method"] == m]) for m in METHODS}
                summary[split]["pairs"][str(budget)] = paired(related, budget, bridge)
            all_rows.extend(rows)
            if split == "test":
                plots(output, rows, groups, budgets)
    examples = summary["test"]["pairs"][str(max(budgets))]["instances"]
    summary["examples"] = sorted(examples, key=lambda row: row["unassigned"]["A"] - row["unassigned"]["D"])[:5]
    export_rows(output, all_rows)
    write(output / "summary.json", summary)
    (output / "report.md").write_text(markdown(summary, cfg), encoding="utf-8")
    print(output, flush=True)
    return summary
