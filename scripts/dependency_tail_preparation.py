"""Compare fixed preparation and an atomic preparation reorder on development snapshots."""

import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median
from time import monotonic_ns

from scripts.dependency_tail_qwen import CONFIG, label_branches, provenance, regenerate, train_items
from vrp2 import tail_decision as td
from vrp2.bridge import Bridge
from vrp2.io import ROOT, digest, files_digest, read, write

OPERATOR = "related-preparation-reorder-v1"


def snapshots(reference, prior):
    seen = set()
    for item in read(reference / "archived-validation.json"):
        key = item["key"]
        path = reference / "validation-archive" / "snapshots" / f"{key}-5000-271.json.gz"
        record = read(path)
        seen.add((item["version"], digest(record["snapshot"]["current"])))
        yield key, "archive", reference / item["file"], record
    training = {version: source for _, source, version in train_items(reference, prior, read(reference / "split.json"))}
    for edition in ("initial", "self"):
        for path in sorted((reference / "labels" / edition).glob("*.json.gz")):
            record = read(path)
            if not record["genuine"] or not record["context"]["coverage"]["partial_entered"]:
                continue
            version = record["version"]
            key = (version, digest(record["snapshot"]["current"]))
            if key not in seen:
                seen.add(key)
                yield path.name.removesuffix(".json.gz"), edition, training[version], record


def bounded_replay(bridge, scene, record, cfg, rule, *, reorder):
    version = scene["version"]
    regenerate(bridge, version, record, cfg["measurement"])
    started = monotonic_ns()
    cutoff = started + cfg["sampling"]["branch_ms"] * 1_000_000
    trace = td.run_tail(bridge, version, cutoff, cfg["measurement"], rule, reorder_preparation=reorder)
    final = bridge.call("finish", version=version)
    elapsed = monotonic_ns() - started
    return {"delivered": final["deliverable"] and started + elapsed <= cutoff, "elapsed_ns": elapsed,
            "unassigned": final["unassigned"], "score": final["score"], "work": trace["work"],
            "trace": trace["trail"], "terminal": final}


def compare(bridge, scene, record, cfg, rule, index):
    bridge.call("load_frozen", version=scene["version"], request=scene["frozen_request"])
    fixed, retimed, replay = None, None, {}
    for arm in ("fixed", "retimed") if index % 2 == 0 else ("retimed", "fixed"):
        rows = label_branches(bridge, scene, record, cfg, reorder_preparation=arm == "retimed", save_witness=True)
        if arm == "fixed":
            fixed = rows
        else:
            retimed = rows
        replay[arm] = bounded_replay(bridge, scene, record, cfg, rule, reorder=arm == "retimed")
    bridge.call("close")
    if len(fixed) != len(retimed):
        raise RuntimeError("unmatched preparation branches")
    for old, new in zip(fixed, retimed):
        prep = (new["first_trial"] or {}).get("preparation") or {}
        if prep.get("status") == "committed":
            if new["first_trial"]["status"] != "committed" or not prep["advanced"] or not all(
                t["after"] <= t["required"] < t["before"] for t in prep["advanced"]
            ):
                raise RuntimeError("preparation commit did not meet the engine's required finish")
        if old["id"] != new["id"]:
            raise RuntimeError("preparation compare used a different candidate")
    return {"fixed": fixed, "retimed": retimed, "bounded": replay}


def summary(rows):
    report = {}
    for group in ("all", "archive", "initial", "self"):
        selected = [r for r in rows if r["origin"] == group or group == "all"]
        counts, reasons = Counter(), Counter()
        for r in selected:
            counts["snapshots"] += 1
            counts["candidates"] += len(r["fixed"])
            for arm in ("fixed", "retimed"):
                counts[f"{arm}_legal"] += sum(b["legal"] for b in r[arm])
                counts[f"{arm}_global"] += sum(b["delivered"] for b in r[arm])
                counts[f"{arm}_local_snapshots"] += any(b["legal"] for b in r[arm])
                counts[f"{arm}_global_snapshots"] += any(b["delivered"] for b in r[arm])
                counts[f"{arm}_bounded_full"] += r["bounded"][arm]["delivered"]
            new_local = []
            new_full = []
            for old, new, c in zip(r["fixed"], r["retimed"], r["candidates"]):
                prep = (new["first_trial"] or {}).get("preparation")
                if prep:
                    reasons[prep["status"]] += 1
                if new["legal"] and not old["legal"]:
                    new_local.append(new)
                    counts["new_local_partial"] += c["moves"][0]["from"] is not None
                if new["delivered"] and not old["delivered"]:
                    new_full.append(new)
                    counts["new_full_partial"] += c["moves"][0]["from"] is not None
            counts["new_local_candidates"] += len(new_local)
            counts["new_global_candidates"] += len(new_full)
            counts["new_local_snapshots"] += bool(new_local)
            counts["new_global_snapshots"] += bool(new_full)
        bounds = {
            arm: {field: median(r["bounded"][arm][field] for r in selected)
                  for field in ("work", "unassigned", "elapsed_ns")} if selected else {}
            for arm in ("fixed", "retimed")
        }
        report[group] = {"counts": dict(counts), "preparation_status": dict(reasons), "bounded_medians": bounds}
    return report


def save_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        tab = csv.writer(out)
        tab.writerow(("case", "origin", "unassigned_start", "partial_anchors", "candidates", "fixed_local", "retimed_local",
                      "fixed_global", "retimed_global", "bounded_fixed_unassigned", "bounded_retimed_unassigned",
                      "bounded_fixed_work", "bounded_retimed_work"))
        for r in rows:
            a, b = r["bounded"]["fixed"], r["bounded"]["retimed"]
            tab.writerow((r["name"], r["origin"], r["unassigned"], r["coverage"]["partial_entered"], len(r["fixed"]),
                          sum(x["legal"] for x in r["fixed"]), sum(x["legal"] for x in r["retimed"]),
                          sum(x["delivered"] for x in r["fixed"]), sum(x["delivered"] for x in r["retimed"]),
                          a["unassigned"], b["unassigned"], a["work"], b["work"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--archive-only", action="store_true")
    arg = parser.parse_args()
    cfg = read(CONFIG)
    frozen = read(arg.reference / "frozen.json")
    if digest(cfg) != frozen["config"]:
        raise ValueError("reuse the declared shared candidate and work limits")
    cases = [case for case in snapshots(arg.reference, arg.prior) if not arg.archive_only or case[1] == "archive"]
    if len({(key, group) for key, group, _, _ in cases}) != len(cases):
        raise ValueError("snapshot names are not unique within their origin")
    source = provenance(cfg)
    source["preparation_runner_hash"] = files_digest(ROOT, [Path(__file__).resolve()])
    manifest = [(key, group, r["entry_hash"], r["pool_hash"]) for key, group, _, r in cases]
    signature = digest([source["code_hash"], source["engine_hash"], source["tail_runner_hash"],
                        source["preparation_runner_hash"], frozen["config"], OPERATOR, manifest])
    rows = []
    with Bridge() as bridge:
        for index, (key, group, path, record) in enumerate(cases):
            out = arg.run / "rows" / group / f"{key}.json.gz"
            if out.exists():
                row = read(out)
                if (row["signature"] != signature or row["entry"] != record["entry_hash"]
                        or row["pool"] != record["pool_hash"] or row["origin"] != group):
                    raise ValueError("saved rows are for a different preparation comparison")
            else:
                scene = read(path)
                if scene["version"] != record["snapshot"]["version"]:
                    raise ValueError("saved snapshot and problem versions differ")
                ctx = record["context"]
                row = {"name": key, "origin": group, "signature": signature, "version": scene["version"],
                       "entry": record["entry_hash"], "pool": record["pool_hash"], "unassigned": ctx["unassigned"],
                       "coverage": ctx["coverage"], "candidates": ctx["candidates"],
                       **compare(bridge, scene, record, cfg, frozen["rule"], index)}
                write(out, row)
            rows.append(row)
            local = [sum(b["legal"] for b in row[k]) for k in ("fixed", "retimed")]
            full = [sum(b["delivered"] for b in row[k]) for k in ("fixed", "retimed")]
            print(key, group, f"candidates={len(row['fixed'])} local={local} full={full}", flush=True)
    write(arg.run / "summary.json", {"signature": signature, "operator": OPERATOR, "manifest": manifest,
                                    "source": source, "limits": cfg["measurement"], "branch_ms": cfg["sampling"]["branch_ms"],
                                    "rule": frozen["rule"], "results": summary(rows)})
    save_table(arg.run / "pairs.csv", rows)


if __name__ == "__main__":
    main()
