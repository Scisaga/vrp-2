"""Replay additional archived business requests and the four vrp-1 pilot sources."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
from base64 import b64decode
from collections import Counter, defaultdict
from pathlib import Path

from scripts.historical_replay import (
    anonymize, audit_warnings, audited_load, check_private_fields, group_shifts, native_history_certifiable, policy_view,
)
from vrp2.bridge import Bridge
from vrp2.io import ENGINE, ROOT, digest, files_digest, read, write


ARMS = {
    "native": ("native", None), "rule": ("rule", None), "qwen": ("learned", None),
    "qwen_rule_repair": ("learned", "rule"), "qwen_learned_repair": ("learned", "learned"),
}
SEEDS = (271, 503, 907)
BUDGET = 1.5
REFERENCE = 0.6


def estimated_edges(problem):
    size = len(problem["locations"])
    return sum(value > 1 for matrix in problem["matrices"] for i, value in enumerate(b64decode(matrix["sources"]))
               if i // size != i % size)


def preserves_known(original, candidate):
    for left, right in zip(original["matrices"], candidate["matrices"], strict=True):
        sources = b64decode(left["sources"])
        for field in ("durations", "distances"):
            a, b = b64decode(left[field]), b64decode(right[field])
            if any(a[i*4:i*4+4] != b[i*4:i*4+4] for i, value in enumerate(sources) if value <= 1):
                return False
    return True


def convert(adapter, source, path, paired=None):
    cmd = [str(adapter), "freeze-v1", str(source), str(path)]
    if paired is not None:
        cmd.append(str(paired))
    subprocess.run(cmd, capture_output=True, check=True, timeout=90)
    return read(path), read(path.with_suffix(".conversion.json"))


def prepare(args):
    corpus, run = args.corpus, args.run
    private = run / "private"
    private.mkdir(parents=True, exist_ok=True)
    index = read(corpus / "index.json")
    entries = {record["path"]: record for record in index["files"]}
    pilots = {p["source_sha256"] for p in read(corpus / "solver-pilot-20261110/cases.json")}
    previous = {p["source_sha256"] for p in read(args.previous_map)}
    pairs = {(p["request"], p["result"]) for p in read(corpus / "evaluation/history-audit/audit.json")["pairs"]
             if p["replay_status"] == "passed"}
    candidates, exclusions, trace = [], Counter(), []
    with Bridge() as bridge:
        for i, case in enumerate(index["cases"]):
            fingerprint = entries[case["request"]]["sha256"]
            relative = case["source"]["relative"].replace(chr(92), "/").lower()
            dated = bool(re.search(r"(?:^|/)vrp_20[0-9]{6}(?:/|$)", relative))
            pilot = fingerprint in pilots
            business = pilot or (dated and not re.search(r"dummy|/test/|example|synthetic|demo", relative))
            if not business and fingerprint not in previous:
                continue
            key = f"H{i:04d}"
            source = corpus / case["request"]
            content = source.read_bytes()
            if entries[case["request"]]["kind"] != "request" or hashlib.sha256(content).hexdigest() != fingerprint:
                raise ValueError("request source differs from the indexed original")
            request, meta = convert(args.adapter, source, private / f"{key}.json")
            reason = audit_warnings(meta["warnings"], json.loads(content.decode("utf-8-sig")))
            if reason:
                if business:
                    exclusions[reason] += 1
                continue
            problem = request["problem"]
            family = "pilot_repeat" if fingerprint in previous else "additional"
            candidate = {"day": problem["horizon"]["startLocal"][:10], "ticket_ids": [t["id"] for t in problem["tickets"]],
                         "previous": fingerprint in previous, "key": key, "row": None}
            candidates.append(candidate)
            if not business or (fingerprint in previous and not pilot):
                continue
            original_estimates = estimated_edges(problem)
            overlay = 0
            if original_estimates:
                for match in case["result_candidates"]:
                    target = match["path"]
                    if (case["request"], target) not in pairs:
                        continue
                    result = corpus / target
                    if entries[target]["kind"] != "result" or hashlib.sha256(result.read_bytes()).hexdigest() != entries[target]["sha256"]:
                        raise ValueError("paired road matrix source differs from its audit")
                    supplemented, info = convert(args.adapter, source, private / f"{key}-paired.json", result)
                    other = supplemented["problem"]
                    if info["paired_coordinate_conflicts"] or not preserves_known(problem, other):
                        continue
                    if estimated_edges(other) >= original_estimates:
                        continue
                    if ({k: v for k, v in other.items() if k != "matrices"} !=
                            {k: v for k, v in problem.items() if k != "matrices"} or
                            request.get("initialSolution") != supplemented.get("initialSolution")):
                        raise ValueError("paired matrix changed the original input")
                    request, problem, overlay = supplemented, other, info["matrix_overlay_edges"]
                    break
            frozen = anonymize(request, key)
            check_private_fields(frozen)
            version = digest(frozen)
            before, after = (audited_load(bridge, version, r) for r in (request, frozen))
            if before[:2] != after[:2] or any(before[2][k] != after[2][k] for k in (
                    "constraints", "routes", "score", "unassigned", "oracle_ok", "physical_ok", "deliverable")):
                raise ValueError("anonymization changed the operational problem")
            if any(a != b for a,b in zip(
                    [[m[k] for k in ("durations","distances","sources")] for m in problem["matrices"]],
                    [[m[k] for k in ("durations","distances","sources")] for m in frozen["problem"]["matrices"]], strict=True)):
                raise ValueError("anonymization changed the road matrix")
            plan = {"group": key, "version": version, "parameters": {"family": "historical"},
                    "frozen_request": frozen, "native_history_certified": native_history_certifiable(frozen["problem"]),
                    "initial_deliverable": after[2]["deliverable"], **policy_view(frozen)}
            file = f"scenes/{key}.json.gz"
            write(run / file, plan)
            # Exclude the anonymous request ID from exact-duplicate detection.
            canonical = {**frozen, "problem": {**frozen["problem"], "id": "H0000"}}
            candidate["row"] = {"key": key, "file": file, "version": version, "digest": digest(plan), "family": family,
                                "canonical": digest(canonical), "tasks": len(problem["tickets"]), "agents": len(problem["agents"]),
                                "estimated_edges": estimated_edges(problem), "overlay_edges": overlay,
                                "original_estimates": original_estimates, "precedences": len(problem.get("precedences", [])),
                                "same_pairs": len(problem.get("relatedPairs", [])), "initial_missing": after[2]["unassigned"]}
            trace.append({"key": key, "source_sha256": fingerprint, "pilot": pilot})
    groups = group_shifts(candidates, 75917, 0.25)
    previous_groups = {g for c, (g, _) in zip(candidates, groups) if c["previous"]}
    rows, seen = [], set()
    for c, (g, _) in zip(candidates, groups):
        row = c["row"]
        if row is None:
            continue
        if row["canonical"] in seen:
            exclusions["identical_frozen_input"] += 1
            continue
        seen.add(row["canonical"])
        rows.append({**row, "shift": g, "overlaps_prior_group": g in previous_groups})
    write(private / "provenance.json", trace)
    write(run / "inputs.json", {"cases": rows, "exclusions": dict(exclusions), "seeds": SEEDS,
                                "full_budget_s": BUDGET, "reference_budget_s": REFERENCE})
    print("prepared", dict(Counter(r["family"] for r in rows)), "shift groups", len({r["shift"] for r in rows}),
          "exclusions", dict(exclusions), flush=True)


def target_time(row, score, certified):
    if not row["deliverable_on_time"] or row["terminal"]["score"] < score:
        return None
    if not certified:
        return None
    return min((h["ns"] for h in row["history"] if h["deliverable"] and h["score"] >= score), default=None)


def report(blocks):
    deliver = {arm: sum(rows[arm]["deliverable_on_time"] for _, _, rows in blocks) for arm in ARMS}
    compare = {}
    for a, b in (("qwen", "rule"), ("qwen", "native"), ("qwen_learned_repair", "qwen_rule_repair"),
                 ("qwen_learned_repair", "qwen")):
        scores = Counter()
        for _, _, rows in blocks:
            x, y = rows[a], rows[b]
            if x["deliverable_on_time"] and y["deliverable_on_time"]:
                sx, sy = x["terminal"]["score"], y["terminal"]["score"]
                scores["win" if sx > sy else "loss" if sx < sy else "tie"] += 1
            else:
                scores["only_first" if x["deliverable_on_time"] else "only_second" if y["deliverable_on_time"] else "neither"] += 1
        compare[f"{a}_vs_{b}"] = dict(scores)
    targets = []
    for item, certified, rows in blocks:
        ref = rows["reference"]
        first = next((h["score"] for h in sorted(ref["history"], key=lambda h: h["ns"]) if h["deliverable"]), None)
        if certified and ref["deliverable_on_time"] and first is not None and ref["terminal"]["score"] > first:
            target = ref["terminal"]["score"]
            targets.append({"key": item["key"], "seed": ref["seed"], "score": target,
                            "candidate_ns": {a: target_time(rows[a], target, certified) for a in ARMS}})
    return {"n": len(blocks), "deliver": deliver, "comparisons": compare, "targets": targets}


def evaluate(args):
    from scripts.native_warmstart import request
    from vrp2.evaluation import hardware, load_selected

    manifest = read(args.run / "inputs.json")
    cfg = read(args.prior / "config.json")
    model, chosen, _, source = load_selected(args.prior, cfg, args.model_dir, "cuda")
    platform = hardware(model)
    meta = {"model": chosen["sha256"], "engine_revision": source["engine_revision"], "engine_hash": source["engine_hash"],
            "code_hash": source["code_hash"], "manifest": digest(manifest), "rule": "scarce", "repair_rounds": 1,
            "hardware": {k: platform[k] for k in ("python", "torch", "cuda", "transformers", "rust", "gpu")},
            "budgets_s": [REFERENCE, BUDGET], "seeds": SEEDS, "native": {"strategy": "Candidate", "threads": 1},
            "runner": files_digest(ROOT, [Path(__file__).resolve(), ROOT / "scripts/native_warmstart.py"])}
    signature = digest(meta)
    blocks = defaultdict(list)
    with Bridge() as bridge:
        # Materialize the model's first GPU call outside the resident-request clock.
        first_path = args.run / manifest["cases"][0]["file"]
        request(bridge, cfg, first_path, "learned", SEEDS[0], BUDGET, model, rule="scarce")
        for i, item in enumerate(manifest["cases"]):
            scene_path = args.run / item["file"]
            scene = read(scene_path)
            if digest(scene) != item["digest"] or scene["version"] != item["version"]:
                raise ValueError("anonymized input changed")
            for j, seed in enumerate(SEEDS):
                rows = {}
                keys = list(ARMS)
                offset = (i + j) % len(keys)
                ordered = keys[offset:] + keys[:offset]
                early = ["reference" if a == "rule" else f"early_{a}" for a in ordered]
                for arm in (ordered + early if (i + j) % 2 else early + ordered):
                    path = args.run / "rows" / f"{item['key']}-{seed}-{arm}.json.gz"
                    if path.exists():
                        row = read(path)
                        if row["signature"] != signature or row["version"] != item["version"]:
                            raise ValueError("cached business replay uses different inputs or code")
                    else:
                        short = arm == "reference" or arm.startswith("early_")
                        method, repair = ARMS["rule" if arm == "reference" else arm.removeprefix("early_")]
                        budget = REFERENCE if short else BUDGET
                        trial = request(bridge, cfg, scene_path, method, seed, budget, model if method == "learned" else None,
                                        rule=meta["rule"], repair=repair)
                        row = trial["row"]
                        if not row["terminal"]["oracle_ok"] or row["version"] != item["version"]:
                            raise RuntimeError("final independent verification failed")
                        committed = [a for a in trial["construction_actions"] or [] if a.get("model") and a["status"] == "committed"]
                        row.update(signature=signature, arm=arm,
                                   learned_remove_count=sum(a["phase"] == "remove" for a in committed),
                                   learned_reinsert_count=sum(a["phase"] == "repair" for a in committed))
                        write(path, row)
                    rows[arm] = row
                blocks[item["family"]].append((item, scene["native_history_certified"], rows))
                print(item["family"], item["key"], seed, "on_time_full",
                      [int(rows[a]["deliverable_on_time"]) for a in ARMS], flush=True)
    short_results = {}
    for name, subset in blocks.items():
        early_blocks = []
        for item, certified, rows in subset:
            early = {a: rows["reference" if a == "rule" else f"early_{a}"] for a in ARMS}
            early_blocks.append((item, certified, {**early, "reference": rows["reference"]}))
        short_results[name] = report(early_blocks)
    write(args.run / "summary.json", {"meta": meta, "signature": signature, "early_groups": short_results,
                                      "groups": {k: report(v) for k, v in blocks.items()}})
    with (args.run / "requests.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("source", "case", "shift", "seed", "arm", "budget_s", "on_time_full", "elapsed_ms",
                         "unassigned", "hard", "medium", "soft"))
        for name, subset in blocks.items():
            for item, _, rows in subset:
                for arm, row in rows.items():
                    end = row["terminal"]
                    writer.writerow((name, item["key"], item["shift"], row["seed"], arm, row["budget_s"],
                                     row["deliverable_on_time"], row["elapsed_ns"]/1e6, end["unassigned"], *end["score"]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "evaluate"))
    cli.add_argument("--run", required=True, type=Path)
    cli.add_argument("--prior", type=Path, default=ROOT / "runs/first-research")
    cli.add_argument("--previous-map", type=Path, default=ROOT / "runs/historical-private/frozen-original/source-map.json")
    cli.add_argument("--corpus", type=Path, default=ENGINE / "corpus")
    cli.add_argument("--adapter", type=Path, default=ENGINE / "target/release" / ("vrp-bench-adapter.exe" if os.name == "nt" else "vrp-bench-adapter"))
    cli.add_argument("--model-dir", type=Path)
    args = cli.parse_args()
    if args.stage == "prepare":
        prepare(args)
    else:
        if args.model_dir is None:
            cli.error("--model-dir is required for evaluation")
        evaluate(args)


if __name__ == "__main__":
    main()
