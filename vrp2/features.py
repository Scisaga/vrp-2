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
