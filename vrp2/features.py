"""使用预先固定的业务量纲，保持地点、资源矩阵和路线位置的引用。"""

from base64 import b64decode

import numpy as np
import torch

from .scenes import UNREACHABLE

TASK_STATIC, RESOURCE_STATIC, TASK_STEP, ROUTE_STEP, GLOBAL_STEP = 12, 12, 13, 10, 11
TASK_EDGE, RESOURCE_EDGE, SLOT_FEATURE = 8, 9, 12
TIME, LEG_TIME, LENGTH, LOAD = 18000.0, 1500.0, 14000.0, 36.0
SCORE = np.array([30.0, 2000.0, 20000.0], dtype=np.float32)


def bounded_scores(values):
    return np.arcsinh(np.asarray(values, dtype=np.float32) / SCORE)


class SceneFeatures:
    def __init__(self, scene, static, device):
        self.device = device
        self.tickets, self.agents = scene["tickets"], scene["agents"]
        self.nt, self.na = len(self.tickets), len(self.agents)
        self.location = np.array([t["location"] for t in self.tickets], dtype=np.intp)
        self.start = np.array([a["start"] for a in self.agents], dtype=np.intp)
        self.end = np.array([a["end"] for a in self.agents], dtype=np.intp)
        self.capacity = np.array([a["capacity"] for a in self.agents], dtype=np.float32)
        self.prefix = static["prefix"]
        projection = scene.get("policy_projection")
        self.historical = projection is not None
        self.time_origin = projection["time_origin"] if self.historical else 0
        self.load_dim = projection["load_dimension"] if self.historical else 0
        self.load_unit = projection["load_unit"] if self.historical else 1.0
        self.windows = np.array([t["window"] for t in self.tickets], dtype=np.float32)
        if self.historical:
            np.clip(self.windows, self.time_origin - 4 * TIME, self.time_origin + 4 * TIME, out=self.windows)
        dst, dur, reachable = [], [], []
        if self.historical:
            problem = scene["frozen_request"]["problem"]
            matrices = [{"n": len(problem["locations"]),
                         "duration": np.frombuffer(b64decode(m["durations"]), dtype="<u4"),
                         "distance": np.frombuffer(b64decode(m["distances"]), dtype="<u4")}
                        for m in problem["matrices"]]
            self.road = np.array([a["matrix"] for a in self.agents], dtype=np.intp)
        else:
            matrices = [scene["matrices"][a["matrix"]] for a in self.agents]
            self.road = np.arange(self.na)
        for matrix in matrices:
            n = matrix["n"]
            times = np.asarray(matrix["duration"], dtype=np.uint32).reshape(n, n)
            distances = np.asarray(matrix["distance"], dtype=np.uint32).reshape(n, n)
            ok = times != UNREACHABLE
            dur.append(np.where(ok, times / LEG_TIME, 4.0))
            dst.append(np.where(ok, distances / LENGTH, 4.0))
            reachable.append(ok)
        self.dur, self.dst, self.reach = map(np.asarray, (dur, dst, reachable))
        if self.historical:
            # 坐标槽由已脱敏矩阵的两个锚点构造。业务评分仍用原始有向时距。
            base = self.dst[self.road[0]]
            sym = ((base + base.T) / 2).clip(0, 1.5)
            first = self.start[0]
            second = int(sym[first].argmax())
            xy = sym[[first, second]].T
            xy = (xy - np.median(xy, axis=0) + 0.45).clip(0, 1)
        else:
            xy = np.asarray(scene["locations"], dtype=np.float32) / LENGTH
        aliases = self.location
        starts, ends = self.windows.T
        interaction = np.maximum(0, np.minimum(ends[:, None], ends) - np.maximum(starts[:, None], starts))
        if self.historical:
            shares = np.bincount(self.road, minlength=len(matrices))
            fwd_t, fwd_d, reachable = (np.average(x[:, aliases[:, None], aliases], axis=0, weights=shares)
                                        for x in (self.dur, self.dst, self.reach))
        else:
            fwd_t, fwd_d, reachable = (x[:, aliases[:, None], aliases].mean(0) for x in (self.dur, self.dst, self.reach))
        self.task_edges = self.tensor(np.stack([fwd_t, fwd_t.T, fwd_d, fwd_d.T, reachable, reachable.T,
                                              aliases[:, None] == aliases, interaction / LEG_TIME], axis=-1))
        admissible = np.zeros((self.nt, self.na), dtype=np.float32)
        for t, candidates in enumerate(static["candidates"]):
            admissible[t, candidates] = 1
        ai = np.arange(self.na)
        tloc, src, sink = aliases[:, None], self.start, self.end
        flags = np.asarray(static["flags"], dtype=np.uint8).reshape(self.nt, self.na)
        original = np.asarray([self.na if t["original"] is None else t["original"] for t in self.tickets])
        self.resource_edges = self.tensor(np.stack([
            admissible, (flags & 1) != 0, original[:, None] == ai,
            self.dur[self.road, src, tloc], self.dur[self.road, tloc, sink], self.dst[self.road, src, tloc], self.dst[self.road, tloc, sink],
            self.reach[self.road, src, tloc], self.reach[self.road, tloc, sink],
        ], axis=-1))
        windows = self.windows if self.historical else [t["window"] for t in self.tickets]
        self.tasks = self.tensor([
            [t["demand"] / LOAD, t["duration"] / LEG_TIME, *[self.relative_time(v) for v in window],
             (window[1] - window[0]) / LEG_TIME, *xy[t["location"]],
             t["pinned"] or bool((scene["execution"] or {}).get("tickets") and i in dict(scene["execution"]["tickets"])),
             *[skill in t["skills"] for skill in range(3)], float(admissible[i].mean())]
            for i, (t, window) in enumerate(zip(self.tickets, windows))
        ])
        self.resources = self.tensor([
            [a["capacity"] / LOAD, *[self.relative_time(v) for v in a["shift"]], *xy[a["start"]], *xy[a["end"]],
             *[skill in a["skills"] for skill in range(3)], self.prefix[i] / 16.0,
             self.dur[self.road[i]][self.reach[self.road[i]]].mean()]
            for i, a in enumerate(self.agents)
        ])

    def relative_time(self, seconds):
        value = (seconds - self.time_origin) / TIME
        return max(-4.0, min(4.0, value)) if self.historical else value

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values, dtype=np.float32), device=self.device)

    def dynamic(self, state):
        view = state["view"]
        task = np.zeros((self.nt, TASK_STEP), np.float32)
        route = np.zeros((self.na, ROUTE_STEP), np.float32)
        for i, (sequence, detail) in enumerate(zip(view["routes"], view["details"])):
            peak = detail["peak"][self.load_dim] / self.load_unit if len(detail["peak"]) > self.load_dim else 0.0
            margin = (self.capacity[i] - peak) / LOAD
            span = (detail["margin"] or 0) / TIME
            route[i] = [len(sequence) / 16.0, peak / LOAD, margin, self.relative_time(detail["end"]),
                        span, detail["travel_s"] / TIME, detail["travel_m"] / LENGTH, *bounded_scores(detail["score"])]
            road = self.road[i]
            for pos, (t, timings) in enumerate(zip(sequence, detail["stops"])):
                arrival, start, end = timings
                prev = self.location[sequence[pos - 1]] if pos else self.start[i]
                nxt = self.location[sequence[pos + 1]] if pos + 1 < len(sequence) else self.end[i]
                tl = self.location[t]
                task[t] = [1, pos / 16.0, self.relative_time(arrival), self.relative_time(start), self.relative_time(end),
                           (self.windows[t, 1] - start) / LEG_TIME, margin, span, pos < self.prefix[i], 0,
                           self.dur[road, prev, tl], self.dur[road, tl, nxt], self.dst[road, prev, tl] + self.dst[road, tl, nxt]]
        task[state["blocked"], 9] = 1
        global_ = [state["phase"] == "construct", state["phase"] == "remove", state["phase"] == "repair",
                   min(state["round"], 32) / 32, state["remaining"], view["unassigned"] / self.nt,
                   *bounded_scores(state["recent"][:3]), state["recent"][3], view["deliverable"]]
        return self.tensor(task), self.tensor(route), self.tensor(global_)

    def positions(self, t, slots, state):
        a = np.asarray([o[0] for o in slots], dtype=np.intp)
        p = np.asarray([o[1] for o in slots], dtype=np.intp)
        routes = state["view"]["routes"]
        before = np.array([self.location[routes[i][j - 1]] if j else self.start[i] for i, j in zip(a, p)])
        after = np.array([self.location[routes[i][j]] if j < len(routes[i]) else self.end[i] for i, j in zip(a, p)])
        seq_length = np.array([len(routes[i]) for i in a])
        tloc = self.location[t]
        road = self.road[a]
        features = np.column_stack([
            p / (seq_length + 1), seq_length / 16, self.dur[road, before, tloc], self.dur[road, tloc, after],
            self.dur[road, before, after], self.dst[road, before, tloc], self.dst[road, tloc, after], self.dst[road, before, after],
            self.reach[road, before, tloc] & self.reach[road, tloc, after], bounded_scores([slot[3] for slot in slots]),
        ])
        return a, self.tensor(features)


DEPENDENCY_NODE, DEPENDENCY_EDGE, DEPENDENCY_LOAD = 27, 22, 8
DEPENDENCY_ACTION, DEPENDENCY_GLOBAL = 12, 16


class DependencyFeatures:
    """Sparse action neighborhoods in the compiled request's index space."""

    def __init__(self, request, static, device):
        self.device = device
        problem = request["problem"]
        self.jobs, self.agents = problem["tickets"], problem["agents"]
        if ([t["id"] for t in self.jobs] != static["ticket_ids"]
                or [a["id"] for a in self.agents] != static["agent_ids"]):
            raise ValueError("compiled task/agent index map differs from frozen request")
        self.nt, self.na = len(self.jobs), len(self.agents)
        self.origin = min((int(a.get("startTime", 0)) for a in self.agents), default=0)
        self.flags = np.asarray(static["flags"], dtype=np.uint8).reshape(self.nt, self.na)
        self.eligible = [set(row) for row in static["candidates"]]
        weights = problem.get("weights", {})
        hard_flags = sum(flag for name, flag in (
            ("agentSkillsAccordWithTicketSkills", 1), ("agentQualificationLevelsMatchTicket", 2), ("sameDepo", 4)
        ) if int(weights.get(name, {}).get("hard", 0)) > 0)
        self.scarcity = [sum(not int(self.flags[t, a]) & hard_flags for a in row) for t, row in enumerate(self.eligible)]
        self.edges = [[] for _ in self.jobs]
        for name, kind in (("precedences", 0), ("related_pairs", 1)):
            for first, second in static[name]:
                self.edges[first].append((second, kind, 1))
                self.edges[second].append((first, kind, -1 if kind == 0 else 1))
        execution = problem.get("execution", {})
        self.actual = {int(row.get("agent", 0)): row.get("initialLoad", {}).get("values", [])
                       for row in execution.get("routes", [])}
        rules = {int(row.get("ticket", 0)): row for row in execution.get("tickets", [])}
        past = [0] * self.nt
        for row in execution.get("pastDependencies", []):
            past[int(row.get("ticket", 0))] += 1
        self.dims = len(problem.get("capacityDimensions", []))
        n = len(problem["locations"])
        self.roads = [[np.frombuffer(b64decode(m[field]), dtype="<u4").reshape(n, n)
                       for field in ("durations", "distances")] for m in problem["matrices"]]
        self.locations = [int(job.get("location", 0)) for job in self.jobs]
        self.earliest = [int(job.get("earliestStart", 0)) for job in self.jobs]
        self.base = []
        for t, job in enumerate(self.jobs):
            first = self.earliest[t]
            last = int(job.get("latestStart", self.origin + 72_000))
            finish = int(job.get("latestEnd", self.origin + 72_000))
            qualification = job.get("qualificationRequired", {})
            rule = rules.get(t, {})
            self.base.append([
                self.time(first), self.time(last), self.time(finish), int(job.get("duration", 0)) / LEG_TIME,
                (last - first) / TIME, len(job.get("skillsRequired", [])) / 4, len(qualification) / 4,
                max(map(float, qualification.values()), default=0) / 4, bool(job.get("depotId")),
                job.get("pinned", False), "onlyAgent" in rule, rule.get("blocked", False),
                rule.get("auxiliary", False), past[t] / 4, "committedLatest" in rule,
            ])

    def time(self, value):
        return max(-5.0, min(5.0, (value - self.origin) / TIME)) if value else 0.0

    def road(self, matrix, first, second):
        duration, distance = (int(table[first, second]) for table in self.roads[matrix])
        reachable = duration < UNREACHABLE - 1
        return (min(12, duration / LEG_TIME), min(12, distance / LENGTH), first == second, reachable)

    def tensor(self, values, width=None):
        data = np.asarray(values, dtype=np.float32)
        if width is not None:
            data = data.reshape((-1, width))
        return torch.as_tensor(data, device=self.device)

    def decision(self, state):
        tasks = {row[0]: row[1:] for row in state["tickets"]}
        agents = {row[0]: row[1:] for row in state["resources"]}
        actions, nodes, relations, loads = [], ([], []), ([], []), ([], [])
        recent = state.get("recent") or {}
        before, after = recent.get("before", [0] * 3), recent.get("after", [0] * 3)
        status = recent.get("status")
        meta = [
            state["unassigned"] / max(1, self.nt), state["remaining_ns"] / 5e9, state["phase"] == "repair",
            len(state["candidates"]) / 6, state["complete"], state["failures"] / max(1, self.nt),
            state["ticks"] / 4000, *bounded_scores(state["score"]),
            *bounded_scores([a - b for a, b in zip(after, before)]),
            status == "committed", status == "rejected", recent.get("kind") == "repair",
        ]
        for i, candidate in enumerate(state["candidates"]):
            anchor = candidate["anchor"]
            kind = candidate["kind"]
            resources = dict(candidate["resources"])
            count = len(candidate["tasks"])
            actions.append([
                kind == "joint", kind == "ready", kind == "repair", count / 14, len(candidate["groups"]) / 14,
                len(candidate["displaced"]) / 7, candidate["variant"] / 5, candidate["options"] / (10 * count),
                candidate["missing"] / 10, self.time(candidate["upper"]), self.scarcity[anchor] / max(1, self.na),
                candidate["validated"],
            ])
            for ticket in candidate["tasks"]:
                owner, start, end, prev, nxt, missing, until, due, group_owner, group, failed = tasks[ticket]
                agent = resources[group]
                rule, job = self.agents[agent], self.jobs[ticket]
                route, route_end, margin, peak, prefix = agents[agent]
                matrix = int(rule.get("matrix", 0))
                early = self.earliest[ticket]
                nodes[0].append([*self.base[ticket], owner is not None, self.time(start), self.time(end), prev is not None,
                                 nxt is not None, missing / 5, self.time(until),
                                 max(-5, min(5, (due - max(early, until)) / TIME)),
                                 group_owner is not None, group_owner == agent, failed / 5,
                                 self.scarcity[ticket] / max(1, self.na)])
                nodes[1].append(i)
                edges = self.edges[ticket] + [(other, 2, direction) for other, direction in ((prev, -1), (nxt, 1))
                                              if other is not None]
                for other, edge_type, direction in edges:
                    partner = tasks.get(other)
                    other_owner, other_start, other_end = partner[:3] if partner else (None, 0, 0)
                    loc_a, loc_b = self.locations[ticket], self.locations[other]
                    if direction < 0:
                        loc_a, loc_b = loc_b, loc_a
                    travel, distance, same, reachable = self.road(matrix, loc_a, loc_b)
                    gap = (other_start - end if direction > 0 else start - other_end) if start and other_start else 0
                    relation = [
                        edge_type == 0, edge_type == 1, edge_type == 2, 0, direction, travel, distance, same,
                        other_owner is not None, other_owner == agent, max(-5, min(5, gap / TIME)),
                        (self.earliest[other] - early) / TIME, 0, 0, 0, 0, reachable, 0, 0, 0, 0,
                        other in candidate["tasks"],
                    ]
                    relations[0].append(relation)
                    relations[1].append(i)
                flag = int(self.flags[ticket, agent])
                qualification = max((float(need) - float(rule.get("qualificationLevels", {}).get(q, 0))
                                     for q, need in job.get("qualificationRequired", {}).items()), default=0)
                travel, distance, same, reachable = self.road(matrix, int(rule.get("startLocation", 0)),
                                                               self.locations[ticket])
                relations[0].append([
                    0, 0, 0, 1, 0, travel, distance, same, owner is not None, owner == agent,
                    self.time(route_end), (early - int(rule.get("startTime", 0))) / TIME,
                    bool(flag & 1), bool(flag & 2), bool(flag & 4), bool(flag & 8),
                    reachable and agent in self.eligible[ticket], margin / TIME, qualification / 4,
                    len(route) / 24, prefix / 12, job.get("originalAgent") == agent,
                ])
                relations[1].append(i)
                demand, capacity = job.get("demand", []), rule.get("capacity", [])
                actual, tolerance = self.actual.get(agent, []), rule.get("capacityTolerancePermille", [])
                for d in range(self.dims):
                    q, cap, load, carried, extra = (int(row[d]) if d < len(row) else 0
                                                   for row in (demand, capacity, peak, actual, tolerance))
                    limit = max(1, cap * (1000 + extra) // 1000)
                    load_type = job.get("type", 0)
                    loads[0].append([d / max(1, self.dims - 1), np.log1p(q) / 10, np.log1p(cap) / 10,
                                     min(5, q / limit), min(5, load / limit), min(5, carried / limit),
                                     max(-5, (limit - load - q) / limit),
                                     load_type in (1, "TICKET_TYPE_DELIVERY")])
                    loads[1].append(i)
        def group(rows, width):
            values, index = rows
            # Candidate rows are contiguous. Segment lengths avoid concurrent
            # additions into the same GPU destination during forward passes.
            lengths = np.bincount(np.asarray(index, dtype=np.intp), minlength=len(actions))
            return self.tensor(values, width), torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        return (self.tensor(meta), self.tensor(actions, DEPENDENCY_ACTION),
                group(nodes, DEPENDENCY_NODE), group(relations, DEPENDENCY_EDGE),
                group(loads, DEPENDENCY_LOAD))
