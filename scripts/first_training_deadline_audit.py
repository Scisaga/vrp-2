"""在验证集给规则请求加 Python 回收计时，复查时限尾部。"""

import argparse
import gc
from pathlib import Path
from time import monotonic_ns

from vrp2.bridge import Bridge
from vrp2.evaluation import request
from vrp2.io import ROOT, read, write


def timed_request(bridge, cfg, run, group, budget):
    cycles, started = [], {}

    def mark(phase, info):
        generation = info["generation"]
        now = monotonic_ns()
        if phase == "start":
            started[generation] = now
        elif generation in started:
            cycles.append((generation, started.pop(generation), now))

    gc.callbacks.append(mark)
    start = monotonic_ns()
    try:
        seed = cfg["measurement"]["seeds"][0]
        row, trace = request(bridge, cfg, lambda: read(run / group["file"]), "A", seed, budget)
    finally:
        gc.callbacks.remove(mark)
    cutoff = start + round(budget * 1e9) - cfg["measurement"]["reserve_ms"] * 1_000_000
    return {"group": group["key"], "budget": budget, "over_ns": row["over_ns"], "runtime_ns": row["elapsed_ns"],
            "max_gc_ns": max((end - begin for _, begin, end in cycles), default=0),
            "gc_crosses_search_cutoff": [(gen, begin - start, end - start) for gen, begin, end in cycles if begin <= cutoff < end],
            "last_decisions_ns": [a["decision_ns"] for a in trace["actions"][-3:]]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.json")
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run, cfg = args.run.resolve(), read(args.config)
    groups = read(run / "split.json")["groups"]["validation"]
    with Bridge() as bridge:
        rows = [timed_request(bridge, cfg, run, group, budget)
                for group in groups for budget in cfg["measurement"]["budgets_s"]]
    write(run / "report/deadline-audit.json", {"scope": "validation_only_A", "records": rows})
    late = [r for r in rows if r["over_ns"]]
    overlaps = sum(bool(r["gc_crosses_search_cutoff"]) for r in late)
    print(f"validation overruns with GC crossing cutoff: {overlaps}/{len(late)}", flush=True)


if __name__ == "__main__":
    main()
