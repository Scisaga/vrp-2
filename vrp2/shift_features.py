"""Structured whole-shift inputs in the engine's compiled index space."""

from base64 import b64decode
from collections import defaultdict

import numpy as np

FEATURES = "whole-cold-shift-relations-v1"
ACTIONS = "whole-shift-preparation-and-affinity-v1"


def units(value):
    return np.clip(np.asarray(value) / 3600.0, -8.0, 8.0)


def shift_features(request, compiled):
    p = request["problem"]
    jobs, agents = p["tickets"], p["agents"]
    if [t["id"] for t in jobs] != compiled["ticket_ids"] or [a["id"] for a in agents] != compiled["agent_ids"]:
        raise ValueError("whole-shift features must use the compiled index map")
    if len(p["capacityDimensions"]) != 2 or p.get("execution") is not None:
        raise ValueError("whole-shift features require static, two-dimensional cold-chain input")
    batches, prerequisites = defaultdict(set), defaultdict(set)
    for first, second in compiled["related_pairs"]:
        if jobs[first].get("type", 0) in (1, "TICKET_TYPE_DELIVERY"):
            first, second = second, first
        batches[first].add(second)
    for first, second in compiled["precedences"]:
        prerequisites[second].add(first)
    ordered = lambda indexes: sorted(indexes, key=lambda t: jobs[t]["id"])
    groups = ordered(batches)
    prepared = ordered({t for g in groups for t in prerequisites[g]})
    carriers = sorted(range(len(agents)), key=lambda a: agents[a]["id"])
    if not groups or not prepared or set(prepared) & set(groups):
        raise ValueError("expected separate preparation and delivery tasks")
    start = np.array([int(agents[a].get("startTime", 0)) for a in carriers])
    origin = int(start.min())
    finish = np.array([int(agents[a].get("endTime", origin + 50400)) for a in carriers])
    capacity = np.array([[int(x) for x in agents[a]["capacity"]] for a in carriers])
    tolerance = np.array([[int(x) for x in agents[a].get("capacityTolerancePermille", [0, 0])] for a in carriers])
    limit = capacity * (1000 + tolerance) // 1000
    earliest = np.array([int(t.get("earliestStart", 0)) for t in jobs])
    duration = np.array([int(t.get("duration", 0)) for t in jobs])
    latest = np.minimum([int(t.get("latestStart", origin + 50400)) for t in jobs],
                        [int(t.get("latestEnd", origin + 50400)) for t in jobs] - duration)
    mask = np.zeros((len(jobs), len(agents)), dtype=bool)
    for t, allowed in enumerate(compiled["candidates"]):
        mask[t, allowed] = True
    weights = p["weights"]
    hard = sum(bit for name, bit in (("agentSkillsAccordWithTicketSkills", 1),
                                  ("agentQualificationLevelsMatchTicket", 2), ("sameDepo", 4))
               if int(weights.get(name, {}).get("hard", 0)) > 0)
    flags = np.asarray(compiled["flags"], dtype=np.uint8).reshape(mask.shape)
    mask = (mask & ((flags & hard) == 0))[:, carriers]
    n = len(p["locations"])
    road = np.stack([np.frombuffer(b64decode(m["durations"]), dtype="<u4").reshape(n, n) for m in p["matrices"]])
    matrix = np.array([int(agents[a].get("matrix", 0)) for a in carriers])
    from_loc = np.array([int(agents[a].get("startLocation", 0)) for a in carriers])
    to_loc = np.array([int(agents[a].get("endLocation", 0)) for a in carriers])
    locations = np.array([int(t.get("location", 0)) for t in jobs])
    prep_index = {t: i for i, t in enumerate(prepared)}
    links = np.zeros((len(groups), len(prepared)), dtype=bool)
    vehicle_allowed, group_rows, pair_rows = [], [], []
    for i, g in enumerate(groups):
        children = ordered(batches[g])
        members = [g, *children]
        pred = list(prerequisites[g])
        if not children or not pred:
            raise ValueError("malformed cold-chain batch")
        links[i, [prep_index[b] for b in pred]] = True
        demand = np.sum([[int(x) for x in jobs[t]["demand"]] for t in children], axis=0)
        eligible = mask[members].all(axis=0) & (limit >= demand).all(axis=1)
        if not eligible.any():
            raise ValueError("batch has no eligible vehicle")
        coords = locations[children]
        outward = road[matrix[:, None], from_loc[:, None], coords]
        back = road[matrix[:, None], coords, to_loc[:, None]]
        direct = road[matrix, from_loc, locations[g]]
        group_rows.append([
            units(earliest[g] - origin), units(latest[g] - origin), units(earliest[children].min() - origin),
            units(latest[children].min() - origin), units(latest[children].max() - origin),
            units(duration[members].sum()), *list(np.log1p(demand) / 10), eligible.mean(),
            len(pred) / 6, units((earliest[pred] + duration[pred]).max() - origin),
            units((latest[pred] + duration[pred]).min() - origin),
            units((latest[children] - earliest[children]).mean()), len(children) / 5,
        ])
        ratios = np.minimum(8, demand / np.maximum(limit, 1))
        pair_rows.append(np.column_stack((
            units(direct), units(outward.min(axis=1)), units(outward.max(axis=1)),
            units(outward.mean(axis=1)), units(back.max(axis=1)), ratios[:, 0], ratios[:, 1],
            from_loc == locations[g],
        )))
        vehicle_allowed.append(eligible)
    allowed = np.asarray(vehicle_allowed)
    prep_allowed = mask[prepared]
    prep_rows = []
    for i, t in enumerate(prepared):
        dependents = np.array(groups)[links[:, i]]
        job = jobs[t]
        grade = max(map(float, job.get("qualificationRequired", {}).values()), default=0)
        prep_rows.append([
            units(earliest[t] - origin), units(latest[t] - origin), units(duration[t]),
            units(latest[t] - earliest[t]), len(dependents) / 6, units(latest[dependents].min() - origin),
            units(earliest[dependents].min() - origin), prep_allowed[i].mean(),
            len(job.get("skillsRequired", [])) / 4, grade / 4,
        ])
    resources = []
    for i, a in enumerate(carriers):
        skills = agents[a].get("skills", [])
        grade = list(map(float, agents[a].get("qualificationLevels", {}).values()))
        resources.append([
            units(start[i] - origin), units(finish[i] - origin), *list(np.log1p(limit[i]) / 10),
            len(skills) / 5, len(grade) / 5, max(grade, default=0) / 4,
            allowed[:, i].mean(), prep_allowed[:, i].mean(), (from_loc == from_loc[i]).mean(),
        ])
    return {"groups": groups, "preparation": prepared, "agents": carriers, "origin": origin,
            "batch": np.asarray(group_rows, dtype=np.float32), "prep": np.asarray(prep_rows, dtype=np.float32),
            "resource": np.asarray(resources, dtype=np.float32), "pairs": np.asarray(pair_rows, dtype=np.float32),
            "allowed": allowed, "links": links, "prep_allowed": prep_allowed}
