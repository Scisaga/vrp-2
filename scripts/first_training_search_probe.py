"""用验证集复查模型移除采样及搜索状态恢复。"""

import argparse
import math
import random
import statistics
from pathlib import Path

import torch

from vrp2.bridge import Bridge
from vrp2.episode import Episode, signature
from vrp2.evaluation import load_selected, request
from vrp2.io import REVISION, ROOT, read, write
from vrp2.model import timed


class SamplingFrame:
    def __init__(self, frame, rng):
        self.frame, self.rng = frame, rng
        self.task, self.insert = frame.task, frame.insert

    @torch.inference_mode()
    def remove(self, movable, counts):
        def perturb(logits):
            return [logit - math.log(-math.log(max(self.rng.random(), 1e-12))) for logit in logits.tolist()]

        def sample():
            sizes, tickets = self.frame.removal(movable, counts)
            count = counts[max(enumerate(perturb(sizes)), key=lambda row: row[1])[0]]
            order = sorted(zip(perturb(tickets), movable), reverse=True)
            return sorted(t for _, t in order[:count])

        return timed(self.frame.metrics, "heads", sample, gpu=self.frame.policy.gpu)


class SamplingPolicy:
    def __init__(self, model, seed):
        self.prepare, self.context = model.prepare, model.context
        self.policy, self.gpu = model, model.gpu
        self.rng = random.Random(seed)

    def step(self, *args):
        return SamplingFrame(self.policy.step(*args), self.rng)


def state_replay(bridge, scene, cfg, model, seed):
    episode = Episode(bridge, scene, cfg, seed, "D", model)
    while episode.ready() and not (episode.phase == "repair" and episode.round == 1):
        episode.step()
    if episode.phase != "repair" or episode.round != 1:
        raise RuntimeError("validation scene did not reach second repair")
    snapshot = episode.snapshot()
    offset = len(episode.trace)
    expected = episode.run()["terminal"]
    expected_signature = signature(episode.trace[offset:])
    episode.restore(snapshot)
    episode.trace = []
    actual = episode.run()["terminal"]
    if actual != expected or expected_signature != signature(episode.trace):
        raise RuntimeError("policy trajectory diverged after restoring the search state")
    bridge.call("close")
    return {"signature": expected_signature, "score": actual["score"], "phase": snapshot["phase"],
            "round": snapshot["round"], "refreshed_context": snapshot["context"]["refresh"], "actions": len(episode.trace)}


def probe(run, cfg, model_dir):
    model, selected, _, _ = load_selected(run, cfg, model_dir, "cuda")
    dev = read(run / "split.json")["groups"]["validation"]
    output = run / "evaluation" / "removal-probe"
    budgets = cfg["measurement"]["budgets_s"]
    variants = ("A", "D_greedy", "D_sampled")
    seed = cfg["measurement"]["seeds"][0]
    measurements = {str(b): {method: [] for method in variants} for b in budgets}
    rank_rows = {str(b): [] for b in budgets}
    with Bridge() as bridge:
        restored = state_replay(bridge, read(run / dev[0]["file"]), cfg, model, seed)
        for group in dev:
            for budget in budgets:
                methods = list(variants)
                random.Random(group["seed"] + round(budget * 1000)).shuffle(methods)
                trial = {}
                for method in methods:
                    path = output / "rows" / f"{group['key']}-{budget:g}-{method}.json.gz"
                    if path.exists():
                        stored = read(path)
                        if stored["checkpoint"] != selected["sha256"]:
                            raise ValueError("removal probe checkpoint mismatch")
                        record = stored["row"]
                    else:
                        mode = "A" if method == "A" else "D"
                        policy = SamplingPolicy(model, seed) if method == "D_sampled" else model
                        record, trace = request(bridge, cfg, lambda: read(run / group["file"]), mode, seed, budget, policy)
                        removed = [tuple(a["action"]["tasks"]) for a in trace["actions"]
                                   if a["status"] == "committed" and a["action"]["kind"] == "remove"]
                        record["removal_sets"] = len(removed)
                        record["distinct_removal_sets"] = len(set(removed))
                        write(path, {"checkpoint": selected["sha256"], "row": record, "trace": trace,
                                     "variant": method, "gumbel_seed": seed if method == "D_sampled" else None})
                    measurements[str(budget)][method].append(record)
                    trial[method] = record["terminal"]["score"]
                rank_rows[str(budget)].append(bridge.call("rank", scores=[trial[m] for m in variants]))
            print(f"removal probe {group['key']}", flush=True)
    results, pair = {}, {}
    for budget in budgets:
        results[str(budget)] = {}
        for method, rows in measurements[str(budget)].items():
            results[str(budget)][method] = {
                "on_time": sum(r["deliverable_on_time"] for r in rows), "timeout": sum(r["over_ns"] > 0 for r in rows),
                "unassigned_mean": statistics.mean(r["terminal"]["unassigned"] for r in rows),
                "backbone_ms_median": statistics.median(r["metrics"].get("backbone_ns", 0) / 1e6 for r in rows),
                "round_median": statistics.median(r["rounds"] for r in rows),
                "size_p50": statistics.median(r["removal_sets"] for r in rows),
                "distinct_p50": statistics.median(r["distinct_removal_sets"] for r in rows),
            }
        wins = [(sampled < greedy, sampled == greedy, sampled > greedy) for _, greedy, sampled in rank_rows[str(budget)]]
        pair[str(budget)] = [sum(column) for column in zip(*wins)]
    summary = {"scope": "validation_only", "instances": len(dev), "seed": seed, "selected": selected["sha256"],
               "policy_state_restore": restored, "measurements": results, "sampled_vs_greedy_win_tie_loss": pair,
               "removal_sampling": "unit-temperature Gumbel top-k without replacement"}
    write(output / "summary.json", summary)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.json")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=ROOT.parent / "models" / f"qwen-{REVISION}")
    args = parser.parse_args()
    probe(args.run.resolve(), read(args.config), args.model_dir)


if __name__ == "__main__":
    main()
