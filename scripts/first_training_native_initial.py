"""在隔离的引擎副本中补测原生初解完成时刻与评分。"""

import argparse
import difflib
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from time import monotonic_ns

from vrp2.bridge import Bridge
from vrp2.io import ENGINE, ROOT, files_digest, read, write
from vrp2.scenes import engine_payload

ANCHOR = "    insert_unassigned(&mut state, shared, &mut rng, &mut evaluated, &mut report);\n    let mut buffers"
MARKER = """    insert_unassigned(&mut state, shared, &mut rng, &mut evaluated, &mut report);
    if let Some(monitor) = shared.monitor {
        let elapsed = shared.started.elapsed();
        monitor.improve(state.score(), elapsed, state.solution().assigned_count());
        shared.stop(StopReason::Completed as u8);
        return evaluated;
    }
    let mut buffers"""


def prepare(run, config):
    base = run / "native-initial-probe"
    app = base / "vrp-2"
    engine = base / "vrp-1"
    app.mkdir(parents=True, exist_ok=True)
    engine.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ENGINE / "Cargo.toml", engine / "Cargo.toml")
    shutil.copytree(ENGINE / "crates/vrp-core", engine / "crates/vrp-core", dirs_exist_ok=True)
    for name in ("bridge", "vrp2", "scripts"):
        shutil.copytree(ROOT / name, app / name, ignore=shutil.ignore_patterns("target", "__pycache__"), dirs_exist_ok=True)
    search = engine / "crates/vrp-core/src/search.rs"
    old = search.read_text(encoding="utf-8")
    if old.count(ANCHOR) != 1:
        raise ValueError("native construction observation anchor differs from pinned engine")
    new = old.replace(ANCHOR, MARKER)
    search.write_text(new, encoding="utf-8", newline="\n")
    patch = "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        fromfile="vrp-1/crates/vrp-core/src/search.rs",
                                        tofile="vrp-1/crates/vrp-core/src/search.rs"))
    (base / "observer.patch").write_text(patch, encoding="utf-8")
    subprocess.run(["cargo", "build", "--locked", "--release", "--manifest-path", "bridge/Cargo.toml"], cwd=app, check=True)
    subprocess.run([sys.executable, "-m", "scripts.first_training_native_initial", "--config", str(config), "--run", str(run),
                    "--measure"], cwd=app, check=True)


def measure(run, cfg):
    test = read(run / "split.json")["groups"]["test"]
    records = []
    with Bridge() as bridge:
        for group in test:
            for budget in cfg["measurement"]["budgets_s"]:
                for seed in cfg["measurement"]["seeds"]:
                    started = monotonic_ns()
                    scene = read(run / group["file"])
                    bridge.call("load", scene=engine_payload(scene))
                    start_search = monotonic_ns()
                    remaining_ms = budget * 1000 - cfg["measurement"]["reserve_ms"] - (start_search - started) / 1e6
                    row = bridge.call("native", version=scene["version"], seed=seed, us=max(0, round(remaining_ms * 1000)))
                    bridge.call("close")
                    final = row["history"][-1] if row["history"] and row["native"]["stop_reason"] == "Completed" else None
                    if final is not None and final["score"] != row["score"]:
                        raise RuntimeError("native construction score differs from oracle")
                    records.append({"group": group["key"], "seed": seed, "budget_s": budget, "initial": final,
                                    "initial_ns": start_search - started + final["search_us"] * 1000 if final else None,
                                    "oracle_ok": row["oracle_ok"], "terminal_in_probe": row["score"], "routes": row["routes"]})
    by_budget = defaultdict(list)
    for row in records:
        if row["initial"]:
            by_budget[str(row["budget_s"])].append(row)
    summary = {}
    for budget, rows in by_budget.items():
        summary[budget] = {"n": len(rows), "initial_ms_p50": statistics.median(r["initial_ns"] / 1e6 for r in rows),
                           "initial_score_mean": [statistics.mean(col) for col in zip(*(r["initial"]["score"] for r in rows))],
                           "initial_unassigned_mean": statistics.mean(r["initial"]["unassigned"] for r in rows)}
    output = run / "report"
    core = ENGINE / "crates/vrp-core"
    write(output / "native-initial.json", {"scope": "construction-only probe", "summary": summary, "records": records,
                                          "engine_hash_with_observer": files_digest(ENGINE, [ENGINE / "Cargo.toml", core / "Cargo.toml", *core.glob("src/**/*.rs")])})
    lines = ["# 原生初解补测", "", "使用固定引擎修订的隔离副本，在原生插入循环结束后记录分数与耗时，然后停止。"
             " 完整原生对照使用主评测的终局与资源记录。", "",
             "| 总时限 | 初解完成数 | 初解时间 P50 ms | 初解 hard / medium / soft 均值 | 未派均值 |", "| --- | ---: | ---: | --- | ---: |"]
    for budget, row in sorted(summary.items(), key=lambda item: float(item[0])):
        score = " / ".join(f"{x:.1f}" for x in row["initial_score_mean"])
        lines.append(f"| {budget} s | {row['n']} | {row['initial_ms_p50']:.3f} | {score} | {row['initial_unassigned_mean']:.2f} |")
    lines.extend(["", "[逐请求初解和路线](native-initial.json)", ""])
    (output / "native-initial.md").write_text("\n".join(lines), encoding="utf-8")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.json")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--measure", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    run, config = args.run.resolve(), args.config.resolve()
    if args.measure:
        measure(run, read(config))
    else:
        prepare(run, config)


if __name__ == "__main__":
    main()
