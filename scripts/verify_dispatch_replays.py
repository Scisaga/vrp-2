"""Re-score frozen business and cold-chain replay routes in a fresh engine session."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from vrp2.bridge import Bridge
from vrp2.io import ENGINE, digest, read, write


def screen_sources(run, corpus):
    """Classify the acquisition batch using the original filing and request metadata only."""
    manifest = read(run / "inputs.json")
    trace = {entry["key"]: entry for entry in read(run / "private/provenance.json")}
    files = {f["sha256"]: f for f in read(corpus / "index.json")["files"] if f["kind"] == "request"}
    fixture = re.compile(r"(?<![a-z])(test(?:ing)?|demo|dummy|sample|example|synthetic|mock)(?![a-z])"
                         r"|测试|样例|模拟|仿真|演示|示例|算例", re.IGNORECASE)
    cases = {}
    for item in manifest["cases"]:
        entry = trace[item["key"]]
        file = files[entry["source_sha256"]]
        data = (corpus / file["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["source_sha256"]:
            raise ValueError("indexed archived request changed")
        original = json.loads(data.decode("utf-8-sig"))
        marked = any(fixture.search(str(original.get(k) or "")) for k in ("name", "desc"))
        if marked:
            category = "archive_test"
        elif item["family"] == "additional":
            category = "new_business"
        elif item["family"] == "pilot_repeat" and entry["pilot"]:
            category = "prior_business"
        else:
            raise ValueError("source does not match the acquisition protocol")
        roads = "estimated" if item["estimated_edges"] else "paired" if item["overlay_edges"] else "original"
        cases[item["key"]] = {"category": category, "roads": roads}
    record = {"input_manifest": digest(manifest), "cases": cases}
    path = run / "source-classes.json"
    if path.exists() and read(path) != record:
        raise ValueError("previously frozen provenance classification changed")
    write(path, record)
    print(dict(Counter(c["category"] for c in cases.values())))


def verify_routes(bridge, version, result):
    proof = bridge.call("verify", version=version, routes=result["routes"], score=result["score"])
    fields = ("routes", "score", "constraints", "unassigned", "physical_ok", "deliverable")
    if not proof["oracle_ok"] or any(proof[k] != result[k] for k in fields if k in result):
        raise ValueError("independent scoring or adoption check differs from the recorded route")
    return proof


def business(bridge, run):
    from scripts.historical_business_replay import ARMS, BUDGET, REFERENCE, SEEDS, report

    manifest, summary = read(run / "inputs.json"), read(run / "summary.json")
    if digest(manifest) != summary["meta"]["manifest"] or digest(summary["meta"]) != summary["signature"]:
        raise ValueError("input or result signature changed")
    classes = read(run / "source-classes.json")
    if classes["input_manifest"] != digest(manifest):
        raise ValueError("source screen belongs to another collection of requests")
    counts = Counter()
    budgets = {"early_groups": REFERENCE, "groups": BUDGET}
    grouped = {label: defaultdict(list) for label in budgets}
    business_groups = {label: defaultdict(list) for label in budgets}
    handoffs = defaultdict(Counter)
    for item in manifest["cases"]:
        scene = read(run / item["file"])
        version = scene["version"]
        if digest(scene) != item["digest"] or digest(scene["frozen_request"]) != version:
            raise ValueError("request fingerprint changed")
        bridge.call("load_frozen", version=version, request=scene["frozen_request"])
        for seed in SEEDS:
            window = {}
            for label, limit in budgets.items():
                block = {}
                for arm in ARMS:
                    saved = arm
                    if label == "early_groups":
                        saved = "reference" if arm == "rule" else f"early_{arm}"
                    row = read(run / "rows" / f"{item['key']}-{seed}-{saved}.json.gz")
                    if (row["signature"], row["version"], row["budget_s"], row["seed"], row["arm"]) != (
                            summary["signature"], version, limit, seed, saved):
                        raise ValueError("paired run does not match the frozen protocol")
                    proof = verify_routes(bridge, version, row["terminal"])
                    on_time = row["elapsed_ns"] <= round(limit * 1e9)
                    if (on_time and proof["deliverable"]) != row["deliverable_on_time"]:
                        raise ValueError("returned route does not match its wall-clock classification")
                    counts["terminals"] += 1
                    counts["timeouts"] += not on_time
                    for stage in ("initial", "warm_seed"):
                        if row[stage] is not None:
                            verify_routes(bridge, version, row[stage])
                            counts[stage] += 1
                    block[arm] = row
                window[label] = block
            for label, block in window.items():
                block["reference"] = window["early_groups"]["rule"]
                grouped[label][item["family"]].append((item, scene["native_history_certified"], block))
                category = classes["cases"][item["key"]]["category"]
                business_groups[label][category].append((item, scene["native_history_certified"], block))
                q = [block[a] for a in ("qwen", "qwen_rule_repair", "qwen_learned_repair")]
                audit = handoffs[f"{category}-{label}"]
                if all(r["initial"] is not None for r in q):
                    audit["all_three_constructed"] += 1
                    audit["identical_initials"] += len({digest(r["initial"]["routes"]) for r in q}) == 1
                audit["model_removed"] += bool(q[-1]["learned_remove_count"])
                audit["model_reinserted"] += bool(q[-1]["learned_reinsert_count"])
                audit["model_rounds_completed"] += q[-1]["rounds"]
        bridge.call("close")
    for label, families in grouped.items():
        if {k: report(v) for k, v in families.items()} != summary[label]:
            raise ValueError("reconstructed quality or time-to-target summary differs")
    stratified = {label: {k: report(v) for k, v in families.items()} for label, families in business_groups.items()}
    return {"counts": counts, "construction": handoffs, "source_classes": digest(classes), "by_provenance": stratified}


def group_assignment(routes, batches):
    assignments = {ticket: a for a, route in enumerate(routes) for ticket in route if ticket in batches}
    if assignments.keys() != batches:
        raise ValueError("a verified full route omitted a batch release")
    companions = defaultdict(set)
    for ticket, agent in assignments.items():
        companions[agent].add(ticket)
    return assignments, {ticket: companions[agent] for ticket, agent in assignments.items()}


def verify_forks(bridge, run):
    from scripts.historical_business_replay import target_time
    from scripts.historical_search_forks import ARMS

    inputs, classes, summary = (read(run / f) for f in ("inputs.json", "source-classes.json", "summary.json"))
    manifest = read(run / "forks/manifest.json")
    if manifest["end_to_end"] != summary["signature"] or classes["input_manifest"] != digest(inputs):
        raise ValueError("search forks and quality targets have different source cohorts")
    cohorts, totals = defaultdict(list), Counter()
    for item in inputs["cases"]:
        category = classes["cases"][item["key"]]["category"]
        if category == "archive_test":
            continue
        scene = read(run / item["file"])
        version = item["version"]
        bridge.call("load_frozen", version=version, request=scene["frozen_request"])
        for seed in inputs["seeds"]:
            row = read(run / "forks" / f"{item['key']}-{seed}.json.gz")
            if (row["signature"], row["version"], row["seed"]) != (manifest["signature"], version, seed):
                raise ValueError("fork does not match the frozen protocol")
            root = verify_routes(bridge, version, row["root"])
            totals["roots"] += 1
            for arm in ARMS:
                trial = row["arms"][arm]
                end = verify_routes(bridge, version, trial["terminal"])
                if trial["resumed_routes"] != digest(root["routes"]):
                    raise ValueError("continuations received different initial routes")
                on_time = trial["elapsed_ns"] <= round(row["budget_s"] * 1e9)
                if trial["deliverable_on_time"] != (on_time and end["deliverable"]):
                    raise ValueError("fork quality is inconsistent with its wall-clock classification")
                totals["terminals"] += 1
                totals["timeouts"] += not on_time
            if row["arms"]["native"]["committed"] or row["arms"]["native"]["rounds"]:
                raise ValueError("plain native continuation ran an extra repair")
            ref = read(run / "rows" / f"{item['key']}-{seed}-reference.json.gz")
            first_full = next((h["score"] for h in sorted(ref["history"], key=lambda h: h["ns"])
                               if h["deliverable"]), None)
            target = ref["terminal"]["score"]
            certified = scene["native_history_certified"]
            times = None
            if certified and ref["deliverable_on_time"] and first_full is not None and target > first_full:
                times = {a: target_time(row["arms"][a], target, certified) for a in ARMS}
            scores = {a: t["terminal"]["score"] if t["deliverable_on_time"] else None for a, t in row["arms"].items()}
            rounds = {a: t["rounds"] for a, t in row["arms"].items()}
            cohorts[category].append({"case": item["key"], "seed": seed, "scores": scores, "target_ns": times,
                                      "rounds": rounds})
        bridge.call("close")
    return {"counts": totals, "cohorts": cohorts}


def cold(bridge, run, prior, search):
    from scripts.dependency_scene_sensitivity import CONDITIONS, scenario
    from scripts.dependency_whole_shift_search import ARMS, summarize

    summary = read(run / "summary.json")
    counts, layouts = Counter(), []
    groups = defaultdict(list)
    for cohort, directory in (("train", prior), ("test", search / "fresh")):
        for item in read(directory / "split.json")["groups"][cohort]:
            scene = read(directory / item["file"])
            version = scene["version"]
            cert = read(directory / "certificates" / (item["key"] + ".json.gz"))
            if digest(cert) != item["certificate_sha256"] or cert["version"] != version:
                raise ValueError("certificate differs from its frozen request")
            static = bridge.call("load_frozen", version=version, request=scene["frozen_request"])
            releases = Counter(pair[0] for pair in static["related_pairs"])
            if len(releases) != item["batches"] or set(releases.values()) != {4}:
                raise ValueError("expected a release with four linked deliveries per batch")
            batches = set(releases)
            witnesses = cert["witnesses"]
            for witness in witnesses:
                if not verify_routes(bridge, version, witness)["deliverable"]:
                    raise ValueError("infeasible certificate")
                counts[f"{cohort}_witnesses"] += 1
            assignment, companions = group_assignment(witnesses[0]["routes"], batches)
            if cohort == "train":
                counts["training_batches"] += len(batches)
                alternatives = [group_assignment(w["routes"], batches)[0] for w in witnesses[1:]]
                counts["batches_with_alternative_carrier"] += sum(
                    any(a[b] != assignment[b] for a in alternatives) for b in batches)
            bridge.call("close")
            if cohort != "test":
                continue
            counts["test_with_distinct_witness_scores"] += len({tuple(w["score"]) for w in witnesses}) > 1
            found = {}
            for condition in CONDITIONS:
                changed = scenario(scene, condition)
                current = changed["version"]
                bridge.call("load_frozen", version=current, request=changed["frozen_request"])
                block = {}
                for arm in [*ARMS, "reference"]:
                    path = run / condition / "rows" / f"{item['key']}-{summary['metadata']['seed']}-{arm}.json.gz"
                    row = read(path)
                    if row["version"] != current or row["signature"] != summary["signature"]:
                        raise ValueError("trial input or policy differs from the recorded result")
                    for stage in ("initial", "terminal"):
                        verify_routes(bridge, current, row[stage])
                        counts[stage] += 1
                    if row["delivered"] != (row["terminal"]["deliverable"] and row["elapsed_ns"] <= row["budget_ms"] * 1e6):
                        raise ValueError("wall-clock delivery classification changed")
                    block[arm] = row
                groups[condition].append(block)
                bridge.call("close")
            bridge.call("load_frozen", version=version, request=scene["frozen_request"])
            for path in sorted((search / "test/rows").glob(f"{item['key']}-*.json.gz")):
                row = read(path)
                if row["delivered"]:
                    original = row["terminal"]
                    if row["version"] != version or not verify_routes(bridge, version, original)["deliverable"]:
                        raise ValueError("previous adopted route has inconsistent provenance")
                    a, c = group_assignment(original["routes"], batches)
                    found[digest(original["routes"])] = {
                        "different_vehicle": sum(a[b] != assignment[b] for b in batches),
                        "different_companions": sum(c[b] != companions[b] for b in batches)}
            bridge.call("close")
            if found:
                layouts.append({"root": item["key"], "distinct": list(found.values())})
    if {k: summarize(v) for k, v in groups.items()} != summary["conditions"]:
        raise ValueError("reconstructed sensitivity summary differs")
    return {"counts": counts, "adopted_layouts": layouts}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("kind", choices=("sources", "business", "forks", "cold"))
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--prior", type=Path, default=Path("runs/dependency-whole-shift"))
    cli.add_argument("--search", type=Path, default=Path("runs/dependency-whole-shift-search"))
    cli.add_argument("--corpus", type=Path, default=ENGINE / "corpus")
    args = cli.parse_args()
    if args.kind == "sources":
        screen_sources(args.run, args.corpus)
        return
    with Bridge() as bridge:
        if args.kind == "forks":
            out = verify_forks(bridge, args.run)
        elif args.kind == "business":
            out = business(bridge, args.run)
        else:
            out = cold(bridge, args.run, args.prior, args.search)
    filename = "forks/verification.json" if args.kind == "forks" else "verification.json"
    write(args.run / filename, out)
    print(out["counts"])


if __name__ == "__main__":
    main()
