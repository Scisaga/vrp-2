"""Fit and test a Qwen search-profile head on downstream solver outcomes."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from scripts.dependency_whole_shift import CONFIG
from vrp2 import whole_shift
from vrp2.bridge import Bridge
from vrp2.dependency_scenes import generate
from vrp2.io import ENGINE, ROOT, digest, files_digest, provenance, read, write


SEARCH_CONFIG = ROOT / "configs/dependency-whole-shift-search.json"
ARMS = ("rule_fixed", "qwen_fixed", "qwen_search")
REFERENCE_MS = 1000


def profiles(config):
    options = {plan["name"]: plan for plan in config["profiles"]}
    if len(options) != len(config["profiles"]) or not options:
        raise ValueError("search profiles require unique names")
    for plan in options.values():
        if (plan["strategy"] not in {"candidate", "alpha_k_opt"}
                or not 2 <= plan["k_opt_depth"] <= 12
                or not 0 <= plan["preserve_ms"] <= plan["repair_ms"] * 0.72
                or not 0 < plan["repair_ms"] < config["budget_ms"]):
            raise ValueError(f"illegal search profile {plan['name']}")
    return options


def feature(context, initial, count):
    hard, medium, soft = initial["score"]
    values = [initial["unassigned"] / count, hard / count, medium / (100 * count), soft / (1000 * count)]
    return context, values


def grade(row):
    return (not row["timeout"], *row["terminal"]["score"])


def fit_head(training, options, settings, device):
    import torch

    features, labels = [], []
    winners = Counter()
    for trials in training:
        first = trials[0]
        if any(r["initial"]["routes"] != first["initial"]["routes"]
               or r["model_prediction_sha256"] != first["model_prediction_sha256"] for r in trials):
            raise RuntimeError("training arms did not receive the same Qwen seed")
        grades = [grade(row) for row in trials]
        good = [score == max(grades) for score in grades]
        if all(good) or not max(grades)[0]:
            continue
        ctx, values = feature(first["search_context"], first["initial"], first["tickets"])
        features.append([*ctx, *values])
        labels.append([win / sum(good) for win in good])
        winners.update(name for name, win in zip(options, good) if win)
    if not features:
        raise RuntimeError("the solver runs did not distinguish between profiles")
    torch.manual_seed(settings["seed"])
    x = torch.tensor(features, device=device)
    y = torch.tensor(labels, device=device)
    head = torch.nn.Linear(x.shape[-1], len(options), device=device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    history = []
    for _ in range(settings["updates"]):
        loss = -(y * head(x).log_softmax(dim=-1)).sum(dim=-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
    if not bool(torch.isfinite(head.weight).all()):
        raise RuntimeError("search-head training produced nonfinite weights")
    return head, {"distinct_training_groups": len(features), "training_winners": dict(winners),
                  "first_loss": history[0], "last_loss": history[-1]}


def decide_with(head, options):
    import torch

    names = list(options)

    @torch.inference_mode()
    def decide(context, initial, tickets, _budget_ms):
        ctx, values = feature(context, initial, tickets)
        logits = head(torch.cat((ctx, ctx.new_tensor(values))))
        return options[names[int(logits.argmax())]]

    return decide


def run_one(bridge, run, scenes, stage, item, seed, budget, arm, shift_cfg, freeze, *,
            policy=None, plan=None, select=None, capture=False, signature):
    path = run / stage / "rows" / f"{item['key']}-{seed}-{arm}.json.gz"
    if path.exists():
        row = read(path)
        if row["signature"] != signature or row["version"] != item["version"]:
            raise ValueError(f"{path.name}: replay uses a different experiment freeze")
        return row
    row = whole_shift.request(bridge, scenes / item["file"], seed, budget, shift_cfg,
                              model=policy, spread=freeze["spread"], search_plan=plan,
                              select_search=select, capture_search=capture)
    actual = row["search_plan"]
    expected = {"candidate": "Candidate", "alpha_k_opt": "AlphaKOpt"}[actual["strategy"]]
    native = row["terminal"]["native"]
    if (row["version"] != item["version"] or native["strategy"] != expected
            or native["k_opt_depth"] != actual["k_opt_depth"] or native["threads"] != 1):
        raise RuntimeError("the engine did not receive the chosen search profile")
    row.update(root=item["key"], arm=arm, tickets=item["coverage"]["tickets"], signature=signature)
    write(path, row)
    print(stage, item["key"], seed, arm, actual["name"], row["terminal"]["score"],
          f"full={int(row['delivered'])}", f"wall={row['elapsed_ns'] / 1e6:.2f}ms", flush=True)
    return row


def best_fixed(sets, options):
    def result(index):
        return (sum(case[index]["delivered"] for case in sets),
                sum(grade(case[index]) > grade(other) for case in sets for other in case))

    best = max(range(len(options)), key=result)
    return list(options)[best], {name: result(i) for i, name in enumerate(options)}


def reached(row, score):
    if not row["delivered"] or row["terminal"]["score"] < score:
        return None
    terminal = row["terminal"]
    handoff = terminal["handoff"]
    if handoff["unassigned"] == 0 and handoff["score"] >= score and row["first_verified_ns"] is not None:
        return row["first_verified_ns"]
    event = next((h for h in terminal["history"] if h["deliverable"] and h["score"] >= score), None)
    return row["native_entry_ns"] + event["search_us"] * 1000 if event else None


def summarize(blocks):
    result = {"pairs": len(blocks), "results": {}, "comparisons": {}, "targets": [],
              "same_qwen_initial": 0}
    for arm in ARMS:
        rows = [b[arm] for b in blocks]
        result["results"][arm] = {"delivered": sum(r["delivered"] for r in rows),
                                  "timeouts": sum(r["timeout"] for r in rows),
                                  "profiles": dict(Counter(r["search_plan"]["name"] for r in rows))}
    for baseline in ("rule_fixed", "qwen_fixed"):
        wins, feasible_wins = Counter(), Counter()
        for case in blocks:
            q, r = case["qwen_search"], case[baseline]
            a, b = grade(q), grade(r)
            verdict = "win" if a > b else "loss" if a < b else "tie"
            wins[verdict] += 1
            if q["delivered"] and r["delivered"]:
                feasible_wins[verdict] += 1
        result["comparisons"][baseline] = {"all": dict(wins), "both_feasible": dict(feasible_wins)}
    for case in blocks:
        q, fixed, ref = (case[a] for a in ("qwen_search", "qwen_fixed", "reference"))
        result["same_qwen_initial"] += q["initial"]["routes"] == fixed["initial"]["routes"]
        if ref["delivered"] and all(row["terminal"]["handoff"]["score"] < ref["terminal"]["score"]
                                    for row in (q, fixed)):
            score = ref["terminal"]["score"]
            result["targets"].append({"root": q["root"], "seed": q["seed"], "score": score,
                                      "qwen_fixed_ns": reached(fixed, score), "qwen_search_ns": reached(q, score)})
    return result


def develop(args, run, cfg, config, options, prior, freeze, stamp, policy):
    from vrp2.training import save_checkpoint, sha_file

    seed, budget = config["training_seed"], config["budget_ms"]
    with Bridge() as bridge:
        training = []
        for item in prior["groups"]["train"]:
            training.append([run_one(bridge, run, args.prior, "training", item, seed, budget, name, cfg, freeze,
                                     policy=policy, plan=plan, capture=True, signature=stamp)
                             for name, plan in options.items()])
        head, stats = fit_head(training, options, config["training"], policy.device)
        fixed = {}
        for arm in ("rule_fixed", "qwen_fixed"):
            cases = []
            for item in prior["groups"]["validation"]:
                cases.append([run_one(bridge, run, args.prior, "validation", item, seed, budget, f"{arm}-{name}",
                                      cfg, freeze, policy=policy if arm == "qwen_fixed" else None,
                                      plan=plan, signature=stamp) for name, plan in options.items()])
            name, review = best_fixed(cases, options)
            fixed[arm] = {"name": name, "review": review}
    path = run / "checkpoints" / "search.pt"
    save_checkpoint(path, {"parameters": head.state_dict(), "options": list(options), "stamp": stamp})
    write(run / "frozen.json", {"stamp": stamp, "checkpoint": sha_file(path), "fixed": fixed, "training": stats})
    print("profiles frozen", fixed, stats, flush=True)


def evaluate(args, run, cfg, config, options, prior, freeze, stamp, policy):
    import torch
    from vrp2.training import sha_file

    locked = read(run / "frozen.json")
    checkpoint = run / "checkpoints" / "search.pt"
    if locked["stamp"] != stamp or sha_file(checkpoint) != locked["checkpoint"]:
        raise ValueError("search profile policy changed after development")
    saved = torch.load(checkpoint, weights_only=True, map_location=policy.device)
    if saved["options"] != list(options) or saved["stamp"] != stamp:
        raise ValueError("search profile output indices changed")
    head = torch.nn.Linear(cfg["policy"]["width"] + 4, len(options), device=policy.device)
    head.load_state_dict(saved["parameters"])
    select = decide_with(head.eval(), options)
    fixed = {arm: options[v["name"]] for arm, v in locked["fixed"].items()}
    split = read(args.fresh / "split.json")
    items = split["groups"]["test"]
    versions = {item["version"] for item in items}
    prior_versions = {item["version"] for roots in prior["groups"].values() for item in roots}
    if len(versions) != len(items) or versions & prior_versions or split["seed"] != config["fresh_seed"]:
        raise ValueError("search evaluation requires disjoint frozen shift groups")
    signature = digest([locked, split])
    results = []
    with Bridge() as bridge:
        for i, item in enumerate(items):
            for j, seed in enumerate(config["evaluation_seeds"]):
                block = {}
                offset = (i + j) % len(ARMS)
                for arm in ARMS[offset:] + ARMS[:offset]:
                    block[arm] = run_one(
                        bridge, run, args.fresh, "test", item, seed, config["budget_ms"], arm, cfg, freeze,
                        policy=None if arm == "rule_fixed" else policy, plan=fixed.get(arm),
                        select=select if arm == "qwen_search" else None, signature=signature)
                block["reference"] = run_one(
                    bridge, run, args.fresh, "test", item, seed, REFERENCE_MS, "reference", cfg, freeze,
                    policy=policy, plan=fixed["qwen_fixed"], signature=signature)
                results.append(block)
    summary = summarize(results)
    write(run / "test" / "summary.json", {"signature": signature, **summary})
    with (run / "test" / "requests.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("root", "seed", "arm", "budget_ms", "profile", "delivered", "elapsed_ms", "hard", "medium", "soft"))
        for block in results:
            for arm, row in block.items():
                writer.writerow((row["root"], row["seed"], arm, row["budget_ms"], row["search_plan"]["name"],
                                 row["delivered"], row["elapsed_ns"] / 1e6, *row["terminal"]["score"]))
    print("test summary", summary, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "develop", "evaluate"))
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--fresh", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path)
    cli.add_argument("--roads", type=Path, default=ENGINE / "corpus/city-industry-matrix/roads")
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    cfg, config = read(CONFIG), read(SEARCH_CONFIG)
    if args.stage == "prepare":
        generate(args.fresh, {**cfg, "seed": config["fresh_seed"], "train_batches": [], "validation_batches": []},
                 args.roads)
        return
    from vrp2.shift_policy import load
    from vrp2.training import sha_file

    freeze, prior = (read(args.prior / name) for name in ("frozen.json", "split.json"))
    if digest(prior) != freeze["split"] or digest(cfg) != freeze["config"]:
        raise ValueError("whole-shift reference split or configuration changed")
    source = provenance(freeze["source"]["engine_revision"])
    checkpoint = args.prior / "checkpoints" / "shift.pt"
    if source["engine_hash"] != freeze["source"]["engine_hash"] or sha_file(checkpoint) != freeze["checkpoint"]:
        raise ValueError("wrong whole-shift engine or model source")
    options = profiles(config)
    runner = files_digest(ROOT, [Path(__file__).resolve()])
    stamp = digest([source["code_hash"], source["engine_hash"], freeze, config, runner])
    write(args.run / "metadata.json", {"source": {"engine_revision": source["engine_revision"],
                                                   "engine_hash": source["engine_hash"],
                                                   "code_hash": source["code_hash"], "runner_hash": runner},
                                      "qwen_checkpoint": freeze["checkpoint"], "config": config, "stamp": stamp})
    policy = load(args.model_dir, cfg, args.device, checkpoint, source)
    action = develop if args.stage == "develop" else evaluate
    action(args, args.run, cfg, config, options, prior, freeze, stamp, policy)


if __name__ == "__main__":
    main()
