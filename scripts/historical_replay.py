"""在本地审核并脱敏既有规划请求，交给同预算热启动对照。"""

import argparse
import re
import random
import subprocess
from base64 import b64decode
from collections import Counter
from copy import deepcopy
from pathlib import Path
from statistics import median
import hashlib
import json
import os

from vrp2.bridge import Bridge
from vrp2.io import ENGINE, ROOT, digest, read, write

SHAPE = "historical-frozen-v1"


def plan_of(value):
    while isinstance(value, dict):
        if "tickets" in value and "agents" in value:
            return value
        value = value.get("plan") or value.get("scenario")
    raise ValueError("indexed request has no plan")


def audit_warnings(warnings, raw):
    config = (raw.get("constraint_configuration") or (raw.get("scenario") or {}).get("constraint_configuration")
              or plan_of(raw).get("constraint_configuration") or {})
    for warning in warnings:
        if "treated as unbounded" in warning:
            continue  # 原请求没有提供该边界。
        if warning.startswith("dependency order enabled") and "ref_ticket_after_dep_ticket" not in config:
            continue  # 与缺省 v2 的 1 hard 一致。
        if "does not support" in warning or "constraint" in warning:
            return "unsupported_or_changed_weight"
        if warning.startswith("dependency order enabled"):
            return "explicit_dependency_weight_changed"
        return "source_requires_repair"
    return None


def has_original_matrix(problem):
    n = len(problem["locations"])
    return all(not source or all(value <= 1 for k, value in enumerate(source) if k // n != k % n)
               for source in (b64decode(matrix.get("sources", "")) for matrix in problem["matrices"]))


def anonymize(original, key):
    result = deepcopy(original)
    problem = result["problem"]
    problem["id"] = key
    horizon = problem.get("horizon", {})
    for field in ("startUnix", "timezone", "startLocal"):
        horizon.pop(field, None)
    problem["locations"] = [{"id": f"L{i:04d}"} for i in range(len(problem["locations"]))]
    for i, matrix in enumerate(problem["matrices"]):
        matrix["profile"] = f"M{i:04d}"
    for i, dimension in enumerate(problem.get("capacityDimensions", [])):
        dimension["name"] = f"C{i:04d}"
        dimension.pop("unit", None)
    depots, skills, qualifications, resources = {}, {}, {}, {}

    def alias(mapping, token, prefix):
        return mapping.setdefault(token, f"{prefix}{len(mapping):04d}")

    for rows, prefix, skill_field, qual_field in (
        (problem["agents"], "A", "skills", "qualificationLevels"),
        (problem["tickets"], "T", "skillsRequired", "qualificationRequired"),
    ):
        for i, row in enumerate(rows):
            row["id"] = f"{prefix}{i:04d}"
            if row.get("resourceId"):
                row["resourceId"] = alias(resources, row["resourceId"], "R")
            if row.get("depotId"):
                row["depotId"] = alias(depots, row["depotId"], "D")
            if skill_field in row:
                row[skill_field] = [alias(skills, s, "S") for s in row[skill_field]]
            if qual_field in row:
                row[qual_field] = {alias(qualifications, s, "Q"): value for s, value in row[qual_field].items()}
    return result


def check_private_fields(value, field=""):
    if isinstance(value, list):
        for child in value:
            check_private_fields(child, field)
    elif isinstance(value, dict):
        for key, child in value.items():
            if field in ("qualificationLevels", "qualificationRequired") and not re.fullmatch(r"Q\d{4}", key):
                raise ValueError("unredacted qualification key")
            check_private_fields(child, key)
    elif isinstance(value, str) and field in ("durations", "distances", "sources"):
        b64decode(value, validate=True)
    elif isinstance(value, str) and value and not re.fullmatch(
        r"(?:[HLMCARTDSQ]\d{4}|-?\d+|(?:TICKET_TYPE|SOLVE_PRESET|SEARCH_STRATEGY|METRIC)_[A-Z_]+)", value
    ):
        raise ValueError("unexpected string in de-identified request")


def policy_view(request):
    problem = request["problem"]
    agents, tickets = problem["agents"], problem["tickets"]
    dimensions = len(problem.get("capacityDimensions", []))
    capacity, demand = ([list(map(int, row.get(field, []))) for row in items]
                        for items, field in ((agents, "capacity"), (tickets, "demand")))

    def value(vector, d):
        return vector[d] if d < len(vector) else 0

    dimension = max(range(dimensions), default=0,
                    key=lambda d: sum(value(x, d) for x in demand) / max(1, sum(value(x, d) for x in capacity)))
    unit = (median([value(x, dimension) for x in capacity if value(x, dimension) > 0]) / 32
            if any(value(x, dimension) > 0 for x in capacity) else max(1.0, sum(value(x, dimension) for x in demand) / (3 * len(tickets))))
    origin = min(int(a.get("startTime", 0)) for a in agents)
    skill_counts = Counter(s for ticket in tickets for s in ticket.get("skillsRequired", []))
    vocab = {skill: i for i, skill in enumerate(sorted(skill_counts, key=lambda s: (-skill_counts[s], s))[:3])}

    def selected(items):
        return [vocab[x] for x in items if x in vocab]

    projected_agents = [{"id": a["id"], "start": a.get("startLocation", 0), "end": a.get("endLocation", 0),
                         "shift": [int(a.get("startTime", 0)), int(a.get("endTime", origin + 72_000))],
                         "capacity": value(cap, dimension) * (1000 + value(a.get("capacityTolerancePermille", []), dimension))
                         // 1000 / unit, "skills": selected(a.get("skills", [])), "matrix": a.get("matrix", 0)}
                        for a, cap in zip(agents, capacity)]
    projected_tickets = [{"id": t["id"], "location": t.get("location", 0), "demand": value(data, dimension) / unit,
                          "duration": int(t.get("duration", 0)), "window": [int(t.get(k, 0)) for k in ("earliestStart", "latestStart")],
                          "pinned": t.get("pinned", False), "original": t.get("originalAgent"),
                          "skills": selected(t.get("skillsRequired", []))} for t, data in zip(tickets, demand)]
    guards = problem.get("execution", {}).get("tickets", [])
    return {"agents": projected_agents, "tickets": projected_tickets,
            "execution": {"tickets": [[g.get("ticket", 0), g["onlyAgent"]] for g in guards if "onlyAgent" in g]} if guards else None,
            "policy_projection": {"time_origin": origin, "load_dimension": dimension, "load_unit": unit}}


def native_history_certifiable(problem):
    weights = problem["weights"]

    def hard(key):
        return int(weights.get(key, {}).get("hard", 0)) > 0

    execution = problem.get("execution", {})
    zero_load = not execution and not any(any(int(d) for d in t.get("demand", [])) for t in problem["tickets"])
    no_precedence = not problem.get("precedences") and not execution.get("pastDependencies")
    return ((hard("agentCapacity") or zero_load)
            and hard("unreachableLeg")
            and (hard("refTicketAfterDepTicket") or no_precedence)
            and (hard("executionConsistency") or not execution))


def audited_load(bridge, key, request):
    static = bridge.call("load_frozen", version=key, request=request)
    view = bridge.call("view")
    initial = bridge.call("verify", version=key, routes=view["routes"], score=view["score"])
    bridge.call("close")
    return [static[k] for k in ("candidates", "flags", "prefix")], view, initial


def group_shifts(cases, seed, ratio):
    # 同一计划日的所有版本连通，共用工单的跨日版本也连通。
    roots = {case["day"]: case["day"] for case in cases}

    def root(day):
        while roots[day] != day:
            day = roots[day]
        return day

    seen = {}
    for case in cases:
        day = case["day"]
        for ticket in case["ticket_ids"]:
            other = seen.setdefault(ticket, day)
            roots[root(day)] = root(other)
    groups = list(dict.fromkeys(root(case["day"]) for case in cases))
    if len(groups) < 2:
        raise RuntimeError("insufficient independent shifts for validation and test")
    random.Random(seed).shuffle(groups)
    labels = {day: f"G{i:03d}" for i, day in enumerate(groups)}
    boundary = min(len(groups) - 1, max(1, round(len(groups) * ratio)))
    validation = set(groups[:boundary])
    return [(labels[root(case["day"])], "validation" if root(case["day"]) in validation else "test") for case in cases]


def prepare(corpus, adapter, private, run, config):
    if private.is_relative_to(run) or run.is_relative_to(private):
        raise ValueError("private conversion directory must be separate from the export directory")
    if (run / "config.json").exists() and read(run / "config.json") != config:
        raise ValueError("select a distinct run directory for a different cohort")
    index = json.loads((corpus / "index.json").read_text(encoding="utf-8-sig"))
    indexed = {record["path"]: record for record in index["files"]}
    exclusions, cases = Counter(), []
    private.mkdir(parents=True, exist_ok=True)
    with Bridge() as bridge:
        for number, entry in enumerate(index["cases"]):
            relative = entry["source"]["relative"].replace(chr(92), "/").lower()
            if "scenario" not in relative or "test" in relative:
                exclusions["legacy_test_resource"] += 1
                continue
            if (not entry["within_target"] or not 0 < entry["tickets"] <= config["max_tasks"]
                    or not 0 < entry["agents"] <= config["max_agents"]):
                exclusions["outside_size_scope"] += 1
                continue
            raw_path = (corpus / entry["request"]).resolve()
            record = indexed[entry["request"]]
            if not raw_path.is_relative_to(corpus / "raw/request") or record["kind"] != "request":
                raise ValueError("index must select original request files")
            content = raw_path.read_bytes()
            if hashlib.sha256(content).hexdigest() != record["sha256"]:
                raise ValueError("source fingerprint differs from index")
            key = f"H{number:04d}"
            local_output = private / f"{key}.json"
            conversion = subprocess.run([str(adapter), "freeze-v1", str(raw_path), str(local_output)], capture_output=True, timeout=60)
            if conversion.returncode:
                (private / f"{key}.stderr").write_bytes(conversion.stderr)
                exclusions["migration_or_compile_failed"] += 1
                continue
            original = read(local_output)
            meta = read(local_output.with_suffix(".conversion.json"))
            problem = original["problem"]
            if not has_original_matrix(problem):
                exclusions["incomplete_original_matrix"] += 1
                continue
            reason = audit_warnings(meta["warnings"], json.loads(content.decode("utf-8-sig")))
            if reason:
                exclusions[reason] += 1
                continue
            day = problem.get("horizon", {}).get("startLocal", "")[:10]
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", day):
                exclusions["unknown_planning_day"] += 1
                continue
            frozen = anonymize(original, key)
            check_private_fields(frozen)
            for before, after in zip(problem["matrices"], frozen["problem"]["matrices"]):
                if any(before.get(f) != after.get(f) for f in ("durations", "distances", "sources")):
                    raise RuntimeError("matrix changed during de-identification")
            before = audited_load(bridge, key, original)
            after = audited_load(bridge, key, frozen)
            if before != after:
                raise RuntimeError("engine behavior changed during de-identification")
            seed = config["split_seed"] + number * 1009
            case = {"group": key, "version": key, "parameters": {"family": "historical"}, "frozen_request": frozen,
                    "native_history_certified": native_history_certifiable(frozen["problem"]),
                    "initial_deliverable": after[2]["deliverable"], **policy_view(frozen)}
            file = f"scenes/{key}.json.gz"
            sha = digest(case)
            if (run / file).exists() and digest(read(run / file)) != sha:
                raise ValueError("existing de-identified case fingerprint differs")
            write(run / file, case)
            row = {"key": key, "file": file, "sha256": sha, "family": "historical", "seed": seed,
                   "tasks": len(problem["tickets"]), "agents": len(problem["agents"]), "initial_unassigned": after[2]["unassigned"],
                   "pinned": sum(t.get("pinned", False) for t in problem["tickets"]),
                   "has_precedence": bool(problem.get("precedences")), "oracle_equivalent": True}
            cases.append({"day": day, "ticket_ids": [t["id"] for t in problem["tickets"]], "row": row,
                          "source_sha256": record["sha256"], "source_relative": entry["request"]})
    partition = {"validation": [], "test": [], "protected": []}
    for case, (group, split) in zip(cases, group_shifts(cases, config["split_seed"], config["validation_fraction"])):
        partition[split].append(case["row"] | {"shift": group})
    write(private / "source-map.json", [{k: case[k] for k in ("day", "source_sha256", "source_relative")} | {"key": case["row"]["key"]}
                                       for case in cases])
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    manifest = {"generator": SHAPE, "preparation_sha256": hashlib.sha256(source).hexdigest(),
                "scope": config["scope"], "groups": partition, "exclusions": dict(exclusions),
                "source_cases": len(index["cases"]), "matrix_policy": "original_complete_only", "privacy_check": "pass"}
    write(run / "config.json", config)
    write(run / "split.json", manifest)
    print({"included": len(cases), "exclusions": dict(exclusions), "split": {
        key: {"cases": len(group), "shift_groups": len({row["shift"] for row in group})} for key, group in partition.items()}}, flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/historical-replay.json")
    parser.add_argument("--corpus", type=Path, default=ENGINE / "corpus")
    parser.add_argument("--adapter", type=Path, default=ENGINE / "target/release" / ("vrp-bench-adapter.exe" if os.name == "nt" else "vrp-bench-adapter"))
    parser.add_argument("--private-work", type=Path, default=ROOT / "runs/historical-private/frozen-original")
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.corpus.resolve(), args.adapter.resolve(), args.private_work.resolve(), args.run.resolve(), read(args.config))


if __name__ == "__main__":
    main()
