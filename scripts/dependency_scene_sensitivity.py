"""Measure two constraint changes on matched cold-chain shifts with frozen policies."""

import argparse
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from scripts.dependency_whole_shift_search import (
    ARMS, CONFIG, REFERENCE_MS, SEARCH_CONFIG, decide_with, profiles, run_one, summarize,
)
from vrp2.bridge import Bridge
from vrp2.io import ROOT, digest, files_digest, provenance, read, write


CONDITIONS = ("original", "capacity_plus_20pct", "windows_plus_15min")


def scenario(scene, condition):
    request = scene["frozen_request"]
    if scene["version"] != digest(request) or request.get("initialSolution"):
        raise ValueError("expected the verified empty frozen request")
    if condition == "original":
        return scene
    request = deepcopy(request)
    problem = request["problem"]
    if condition == "capacity_plus_20pct":
        for agent in problem["agents"]:
            agent["capacity"] = [str((int(limit) * 120 + 99) // 100) for limit in agent["capacity"]]
    elif condition == "windows_plus_15min":
        for ticket in problem["tickets"]:
            ticket["earliestStart"] = str(max(0, int(ticket.get("earliestStart", 0)) - 900))
            for key in ("latestStart", "latestEnd"):
                ticket[key] = str(min(86_399, int(ticket[key]) + 900))
    else:
        raise ValueError(f"unknown scenario condition {condition}")
    return {"version": digest(request), "frozen_request": request}


def main():
    import torch
    from vrp2.shift_policy import load
    from vrp2.training import sha_file

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prior", type=Path, required=True)
    cli.add_argument("--search", type=Path, required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path, required=True)
    args = cli.parse_args()
    cfg, config = read(CONFIG), read(SEARCH_CONFIG)
    freeze, prior_split = (read(args.prior / f) for f in ("frozen.json", "split.json"))
    locked, metadata = (read(args.search / f) for f in ("frozen.json", "metadata.json"))
    split = read(args.search / "fresh/split.json")
    source = provenance(freeze["source"]["engine_revision"])
    checkpoint = args.prior / "checkpoints/shift.pt"
    head_path = args.search / "checkpoints/search.pt"
    if (digest(cfg) != freeze["config"] or digest(prior_split) != freeze["split"] or
            config != metadata["config"] or split["seed"] != config["fresh_seed"] or
            freeze["checkpoint"] != sha_file(checkpoint) or locked["checkpoint"] != sha_file(head_path) or
            source["engine_hash"] != metadata["source"]["engine_hash"] or
            source["code_hash"] != metadata["source"]["code_hash"]):
        raise ValueError("input, policy, or engine differs from the frozen search experiment")
    options = profiles(config)
    policy = load(args.model_dir, cfg, "cuda", checkpoint, source)
    saved = torch.load(head_path, weights_only=True, map_location=policy.device)
    if saved["options"] != list(options) or saved["stamp"] != locked["stamp"]:
        raise ValueError("search head differs from the frozen profile library")
    head = torch.nn.Linear(cfg["policy"]["width"] + 4, len(options), device=policy.device)
    head.load_state_dict(saved["parameters"])
    select = decide_with(head.eval(), options)
    fixed = {arm: options[v["name"]] for arm, v in locked["fixed"].items()}
    seed = config["evaluation_seeds"][0]
    meta = {"seed": seed, "budget_ms": config["budget_ms"], "reference_ms": REFERENCE_MS,
            "conditions": CONDITIONS, "split": digest(split), "frozen_search": digest(locked),
            "parent": metadata, "runner_hash": files_digest(ROOT, [Path(__file__).resolve()])}
    signature = digest(meta)
    results = defaultdict(list)
    with Bridge() as bridge:
        warm = read(args.prior / prior_split["groups"]["validation"][0]["file"])
        static = bridge.call("load_frozen", version=warm["version"], request=warm["frozen_request"])
        policy.choose(warm["frozen_request"], static, defaultdict(int))
        bridge.call("close")
        for i, item in enumerate(split["groups"]["test"]):
            base = read(args.search / "fresh" / item["file"])
            if base["version"] != item["version"]:
                raise ValueError("frozen test request differs from its split")
            for j in range(len(CONDITIONS)):
                condition = CONDITIONS[(i + j) % len(CONDITIONS)]
                changed = scenario(base, condition)
                scenes = args.run / "inputs" / condition
                write(scenes / item["file"], changed)
                trial = {**item, "version": changed["version"]}
                offset = (i + 2 * j) % len(ARMS)
                block = {}
                for arm in ARMS[offset:] + ARMS[:offset]:
                    block[arm] = run_one(bridge, args.run, scenes, condition, trial, seed, config["budget_ms"],
                                         arm, cfg, freeze, policy=None if arm == "rule_fixed" else policy,
                                         plan=fixed.get(arm), select=select if arm == "qwen_search" else None,
                                         signature=signature)
                block["reference"] = run_one(bridge, args.run, scenes, condition, trial, seed, REFERENCE_MS,
                                             "reference", cfg, freeze, policy=policy, plan=fixed["qwen_fixed"],
                                             signature=signature)
                results[condition].append(block)
    write(args.run / "summary.json", {"metadata": meta, "signature": signature,
                                     "conditions": {c: summarize(results[c]) for c in CONDITIONS}})


if __name__ == "__main__":
    main()
