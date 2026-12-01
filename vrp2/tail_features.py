"""Sparse, pre-trial features for the closed-route tail menu."""

from itertools import chain
from math import log1p

import numpy as np
import torch

from .features import DEPENDENCY_ACTION, DEPENDENCY_EDGE, DEPENDENCY_LOAD, DEPENDENCY_NODE, bounded_scores


def scale(seconds, divisor=3600.0):
    return max(-5.0, min(5.0, seconds / divisor))


def vecsum(rows, dims):
    return [sum(values) for values in zip(*rows)] if rows else [0] * dims


class TailFeatures:
    """Use the existing relation modules with a new input/label version."""

    def __init__(self, device):
        self.device = device

    def tensor(self, values, width=None):
        values = np.asarray(values, dtype=np.float32)
        if width is not None:
            values = values.reshape((-1, width))
        return torch.as_tensor(values, device=self.device)

    def decision(self, state):
        jobs, agents = state["jobs"], state["agents"]
        qualification = max(agents, 1)
        tasks = {t["id"]: t for t in state["tickets"]}
        routes = {a["id"]: a for a in state["routes"]}
        groups = dict(state["groups"])
        origin = min(a["start"] for a in routes.values())
        cov = state["coverage"]
        recent = state["recent"]
        meta = [
            state["unassigned"] / max(1, jobs), state["remaining_ns"] / 5e9, 1,
            len(state["candidates"]) / 192, cov["cutoff"] is None, cov["partial"] / 16,
            cov["whole"] / 16, *bounded_scores(state["score"]),
            recent.get("tried", 0) / 192, recent.get("work", 0) / 256,
            recent.get("failure", {}).get("route_timing", 0) / 192,
            recent.get("status") == "committed", recent.get("status") == "unchanged",
            cov["distinct_anchors"] / 16,
        ]
        group_loads = {}
        for group, members in groups.items():
            ds = len(tasks[members[0]]["demand"])
            group_loads[group] = (
                vecsum([tasks[t]["demand"] for t in members if tasks[t]["delivery"]], ds),
                vecsum([tasks[t]["demand"] for t in members if tasks[t]["delivery"] and
                        tasks[t]["owner"] is not None], ds),
            )
        route_facts = {}
        for a, r in routes.items():
            stops = [tasks[t] for t in r["stops"]]
            current_slack = [t["latest"] - t["scheduled"][0] for t in stops if t["scheduled"]]
            route_facts[a] = (len({t["group"] for t in stops}), scale(min(current_slack, default=7200)))

        actions, nodes, edges, loads = [], [], [], []
        sizes = ([], [], [])
        for candidate in state["candidates"]:
            moves = candidate["moves"]
            membership = {t for m in moves for t in groups[m["group"]]}
            dest = set(chain((m["to"] for m in moves), (m["from"] for m in moves if m["from"] is not None)))
            margins = [scale(routes[a]["margin"] or 0) for a in dest]
            facts = (len(nodes), len(edges), len(loads))
            actions.append([
                candidate["mode"] == mode for mode in ("home", "home_exchange", "relocate", "unassigned")
            ] + [
                candidate["missing"] / 5, candidate["scarcity"] / qualification, len(moves) / 3,
                len(dest) / 3, scale(candidate["slack"]), scale(candidate["approach"]),
                candidate["spare"], min(margins, default=0),
            ])
            for k, move in enumerate(moves):
                target, source = move["to"], move["from"]
                route = routes[target]
                route_groups, route_slack = route_facts[target]
                for t in groups[move["group"]]:
                    job = tasks[t]
                    start, end = job["scheduled"] or (origin, origin)
                    pre = job["pred"]
                    pred_missing = sum(tasks.get(b, {}).get("scheduled") is None for b in pre)
                    local_wait = max((tasks.get(b, {}).get("scheduled") or (0, 0))[-1] for b in pre) if pre else 0
                    nodes.append([
                        scale(job["earliest"] - origin), scale(job["latest"] - origin), scale(job["ready"] - origin),
                        scale(job["duration"], 600), scale(job["latest"] - job["ready"]), job["delivery"],
                        job["owner"] is not None, job["owner"] == target, job["locked"], len(pre) / 6,
                        len(job["succ"]) / 6, pred_missing / 6, scale(local_wait - origin),
                        scale(start - origin), scale(end - origin), job["previous"] is not None, job["next"] is not None,
                        scale(job["latest"] - start), job["qualified"] / qualification,
                        k == 0, k == 1, k == 2, source is None, source == target,
                        len(route["stops"]) / 32, route_groups / 7, route_slack,
                    ])
                    for tag, neighbors in enumerate((pre, job["succ"], [job["previous"], job["next"]])):
                        for i, other in enumerate(neighbors):
                            if other is None or other not in tasks:
                                continue
                            peer = tasks[other]
                            window = (peer["scheduled"] or (0, 0))
                            forward = tag == 1 or (tag == 2 and i == 1)
                            gap = window[0] - end if forward else start - window[1]
                            edges.append([
                                tag == 0, tag == 1, tag == 2, 0, 1 if forward else -1, int(other in membership),
                                peer["group"] == job["group"], peer["owner"] is not None,
                                peer["owner"] == target, peer["owner"] == source and source is not None,
                                scale(gap) if peer["scheduled"] and job["scheduled"] else 0,
                                scale(peer["latest"] - peer["ready"]), peer["locked"], peer["delivery"],
                                scale(peer["ready"] - job["ready"]), k == 0, k == 1, k == 2,
                                scale(route["margin"] or 0), route_groups / 7, route_slack, peer["scheduled"] is None,
                            ])
                # A transfer links the occupied target to the next displaced
                # group. All affected route facts come from the original state.
                edges.append([
                    0, 0, 0, 1, 1, k + 1 < len(moves) and moves[k + 1]["from"] == target,
                    source == target, source is not None, 0, 0, scale(route["margin"] or 0),
                    scale(route["start"] - origin), 0, 0, scale((route["end"] or origin) - origin),
                    k == 0, k == 1, k == 2, len(route["stops"]) / 32, route_groups / 7, route_slack,
                    source is None,
                ])
            for a in sorted(dest):
                current = routes[a]
                for i, (peak, capacity) in enumerate(zip(current["load"], current["limits"])):
                    inc = sum(group_loads[m["group"]][0][i] for m in moves if m["to"] == a)
                    dec = sum(group_loads[m["group"]][1][i] for m in moves if m["from"] == a)
                    limit = max(1, capacity)
                    loads.append([i / max(1, len(current["load"]) - 1), log1p(inc) / 10, log1p(capacity) / 10,
                                  inc / limit, peak / limit, dec / limit, (capacity - peak - inc + dec) / limit,
                                  a == moves[0]["to"]])
            for counts, rows, previous in zip(sizes, (nodes, edges, loads), facts):
                counts.append(len(rows) - previous)

        def packed(rows, counts, width):
            return self.tensor(rows, width), torch.as_tensor(counts, dtype=torch.long, device=self.device)

        return (self.tensor(meta), self.tensor(actions, DEPENDENCY_ACTION),
                packed(nodes, sizes[0], DEPENDENCY_NODE), packed(edges, sizes[1], DEPENDENCY_EDGE),
                packed(loads, sizes[2], DEPENDENCY_LOAD))
