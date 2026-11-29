"""使用预先固定的业务量纲，保持地点、资源矩阵和路线位置的引用。"""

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
        self.windows = np.array([t["window"] for t in self.tickets], dtype=np.float32)
        self.demand = np.array([t["demand"] for t in self.tickets], dtype=np.float32)
        xy = np.asarray(scene["locations"], dtype=np.float32) / LENGTH
        dst, dur, reachable = [], [], []
        for a in self.agents:
            matrix = scene["matrices"][a["matrix"]]
            n = matrix["n"]
            times = np.asarray(matrix["duration"], dtype=np.uint32).reshape(n, n)
            distances = np.asarray(matrix["distance"], dtype=np.uint32).reshape(n, n)
            ok = times != UNREACHABLE
            dur.append(np.where(ok, times / LEG_TIME, 4.0))
            dst.append(np.where(ok, distances / LENGTH, 4.0))
            reachable.append(ok)
        self.dur, self.dst, self.reach = map(np.asarray, (dur, dst, reachable))
        aliases = self.location
        starts, ends = self.windows.T
        interaction = np.maximum(0, np.minimum(ends[:, None], ends) - np.maximum(starts[:, None], starts))
        fwd_t = self.dur[:, aliases[:, None], aliases].mean(0)
        fwd_d = self.dst[:, aliases[:, None], aliases].mean(0)
        reachable = self.reach[:, aliases[:, None], aliases].mean(0)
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
            self.dur[ai, src, tloc], self.dur[ai, tloc, sink], self.dst[ai, src, tloc], self.dst[ai, tloc, sink],
            self.reach[ai, src, tloc], self.reach[ai, tloc, sink],
        ], axis=-1))
        self.tasks = self.tensor([
            [t["demand"] / LOAD, t["duration"] / LEG_TIME, *[v / TIME for v in t["window"]],
             (t["window"][1] - t["window"][0]) / LEG_TIME, *xy[t["location"]],
             t["pinned"] or bool((scene["execution"] or {}).get("tickets") and i in dict(scene["execution"]["tickets"])),
             *[skill in t["skills"] for skill in range(3)], float(admissible[i].mean())]
            for i, t in enumerate(self.tickets)
        ])
        self.resources = self.tensor([
            [a["capacity"] / LOAD, *[v / TIME for v in a["shift"]], *xy[a["start"]], *xy[a["end"]],
             *[skill in a["skills"] for skill in range(3)], self.prefix[i] / 16.0,
             self.dur[i][self.reach[i]].mean()]
            for i, a in enumerate(self.agents)
        ])

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values, dtype=np.float32), device=self.device)

    def dynamic(self, state):
        view = state["view"]
        task = np.zeros((self.nt, TASK_STEP), np.float32)
        route = np.zeros((self.na, ROUTE_STEP), np.float32)
        for i, (sequence, detail) in enumerate(zip(view["routes"], view["details"])):
            margin = (self.capacity[i] - detail["peak"][0]) / LOAD
            span = detail["margin"] / TIME
            route[i] = [len(sequence) / 16.0, detail["peak"][0] / LOAD, margin, detail["end"] / TIME,
                        span, detail["travel_s"] / TIME, detail["travel_m"] / LENGTH, *bounded_scores(detail["score"])]
            for pos, (t, timings) in enumerate(zip(sequence, detail["stops"])):
                arrival, start, end = timings
                prev = self.location[sequence[pos - 1]] if pos else self.start[i]
                nxt = self.location[sequence[pos + 1]] if pos + 1 < len(sequence) else self.end[i]
                tl = self.location[t]
                task[t] = [1, pos / 16.0, arrival / TIME, start / TIME, end / TIME,
                           (self.windows[t, 1] - start) / LEG_TIME, margin, span, pos < self.prefix[i], 0,
                           self.dur[i, prev, tl], self.dur[i, tl, nxt], self.dst[i, prev, tl] + self.dst[i, tl, nxt]]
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
        features = np.column_stack([
            p / (seq_length + 1), seq_length / 16, self.dur[a, before, tloc], self.dur[a, tloc, after],
            self.dur[a, before, after], self.dst[a, before, tloc], self.dst[a, tloc, after], self.dst[a, before, after],
            self.reach[a, before, tloc] & self.reach[a, tloc, after], bounded_scores([slot[3] for slot in slots]),
        ])
        return a, self.tensor(features)
