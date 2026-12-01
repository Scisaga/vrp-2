"""固定实验会话、在线截止时间和可恢复的分支状态。"""

import copy
import random
from collections import defaultdict
from time import monotonic_ns

from .io import digest
from .scenes import open_scene

MODES = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def kind_insert(t, slot):
    agent, at = slot[:2]
    return {"kind": "insert", "task": t, "agent": agent, "at": at}


def counts_for(n, choices):
    return sorted({min(n, value) for value in choices if n > 0})


def as_tuple(value):
    return tuple(as_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value


def signature(trail):
    return digest([{"action": a["action"], "status": a["status"], "score": a["after"], "phase": a["phase"]} for a in trail])


class Episode:
    def __init__(self, bridge, scene, cfg, seed, mode="A", model=None, *, started=None, deadline=None,
                 rule="random", rounds=None, limit=None, ablation="normal", trace=True, retry_failures=True):
        self.bridge, self.scene, self.cfg, self.model = bridge, scene, cfg, model
        self.roles, self.rule = MODES[mode], rule
        self.rng = random.Random(seed)
        self.started = started if started is not None else monotonic_ns()
        self.deadline = deadline
        self.reserve_ns = cfg["measurement"]["reserve_ms"] * 1_000_000
        self.round_limit = cfg["sampling"]["rounds"] if rounds is None and deadline is None else rounds
        self.limit = cfg["sampling"]["episode_ticks"] if limit is None and deadline is None else limit
        self.ablation = ablation
        self.retry_failures = retry_failures
        self.trace = [] if trace else None
        self.history = []
        self.context_refs = {}
        self.metrics = defaultdict(int)
        self.static = open_scene(bridge, scene)
        self.predecessors = defaultdict(list)
        self.time_neighbors = defaultdict(list)
        self.related = defaultdict(list)
        if self.static["precedence_enabled"]:
            for first, second in self.static["precedences"]:
                self.predecessors[second].append(first)
                self.time_neighbors[first].append(second)
                self.time_neighbors[second].append(first)
        if self.static["related_enabled"]:
            for first, second in self.static["related_pairs"]:
                self.related[first].append(second)
                self.related[second].append(first)
        self.protected = {t for t, item in enumerate(scene["tickets"]) if item["pinned"]}
        self.protected.update(t for t, _ in (scene["execution"] or {}).get("tickets", []))
        self.view = bridge.call("view")
        self.owners = self.assignments(self.view)
        self.route_versions = [0] * len(self.view["routes"])
        self.state_version = 0
        self.cycle_version = 0
        self.blocked = {}
        self.case = None
        self.phase, self.round, self.phase_moves = "construct", 0, 0
        self.ticks = self.view["ticks"]
        self.context, self.cache, self.refreshes = None, None, 0
        self.recent = [0, 0, 0, 0]
        self.initial, self.first, self.stop_reason = None, None, None
        self.reset_order()
        self.refresh("construct_start")
        self.incumbent()

    def spent_ns(self):
        return monotonic_ns() - self.started

    def budget(self):
        remaining_ns = None if self.deadline is None else self.deadline - self.reserve_ns - monotonic_ns()
        return {"limit": self.limit, "us": None if remaining_ns is None else max(0, remaining_ns // 1000)}

    def fraction(self):
        if self.deadline is not None:
            return max(0.0, (self.deadline - self.reserve_ns - monotonic_ns()) / (self.deadline - self.started))
        return max(0.0, 1.0 - self.ticks / max(self.limit, 1))

    def active(self):
        budget = self.budget()
        if budget["us"] == 0 or (self.limit is not None and self.ticks >= self.limit):
            self.stop_reason = "deadline" if self.deadline is not None else "engine_limit"
        return self.stop_reason is None

    def reset_order(self):
        if not self.retry_failures:
            self.blocked.clear()
        self.order = list(range(len(self.scene["tickets"])))
        self.rng.shuffle(self.order)
        if self.rule == "scarce":
            tickets = self.scene["tickets"]
            self.order.sort(key=lambda t: (len(self.static["candidates"][t]), tickets[t]["window"][1]))
        if self.rule == "due":
            self.order.sort(key=lambda t: self.scene["tickets"][t]["window"][1])

    def movable(self):
        return [t for route in self.view["routes"] for t in route if t not in self.protected]

    @staticmethod
    def assignments(view):
        return {t: a for a, route in enumerate(view["routes"]) for t in route}

    def failure_version(self, task, cyclic):
        neighbors = (*self.time_neighbors[task], *self.related[task])
        owners = tuple(self.owners.get(t, -1) for t in neighbors)
        routes = set(self.static["candidates"][task]).union(a for a in owners if a >= 0)
        return (self.state_version if cyclic or self.view.get("timing_blocked") else self.cycle_version,
                owners, tuple((a, self.route_versions[a]) for a in sorted(routes)))

    def mark_failure(self, task, result):
        cyclic = result.get("cyclic_trial", False)
        reason = ("precedence_not_ready" if any(t not in self.owners for t in self.predecessors[task])
                  else "no_improving_slot")
        self.blocked[task] = {"reason": reason, "cyclic": cyclic, "version": self.failure_version(task, cyclic)}

    def available(self):
        result = []
        for t in self.order:
            if t in self.owners or not self.static["candidates"][t]:
                continue
            failure = self.blocked.get(t)
            if failure is not None:
                if not self.retry_failures or failure["version"] == self.failure_version(t, failure["cyclic"]):
                    continue
                del self.blocked[t]
                self.metrics["reopened_tasks"] += 1
            result.append(t)
        return result

    def dynamic(self):
        return {"view": self.view, "phase": self.phase, "round": self.round, "remaining": self.fraction(),
                "recent": self.recent, "blocked": sorted(self.blocked),
                "failures": {str(t): failure["reason"] for t, failure in self.blocked.items()}}

    def refresh(self, reason):
        self.refreshes += 1
        self.context = {**self.dynamic(), "refresh": self.refreshes, "reason": reason}
        self.context_refs[str(self.refreshes)] = self.context
        self.cache = None

    def incumbent(self):
        v = self.view
        value = {"ns": self.spent_ns(), "score": v["best_score"], "unassigned": v["best_unassigned"],
                 "deliverable": v["deliverable"], "ticks": self.ticks}
        if not self.history or any(value[k] != self.history[-1][k] for k in ("score", "unassigned", "deliverable")):
            self.history.append(value)
        if v["deliverable"] and self.first is None:
            confirm = self.bridge.call("finish", version=self.scene["version"])
            if not confirm["deliverable"]:
                raise RuntimeError("incremental deliverability differs from oracle")
            self.first = self.spent_ns()

    def update(self, view=None):
        next_view = self.bridge.call("view") if view is None else view
        changed = {a for a, (old, new) in enumerate(zip(self.view["routes"], next_view["routes"])) if old != new}
        if changed:
            self.state_version += 1
            if self.view.get("timing_blocked") or next_view.get("timing_blocked"):
                self.cycle_version = self.state_version
            next_owners = self.assignments(next_view)
            # Include old and new timing components. A downstream route can
            # become relevant to a trial even if its committed times stayed put.
            if self.time_neighbors:
                coupled = defaultdict(set)
                for owners in (self.owners, next_owners):
                    for first, second in self.static["precedences"]:
                        a, b = owners.get(first), owners.get(second)
                        if a is not None and b is not None and a != b:
                            coupled[a].add(b)
                            coupled[b].add(a)
                frontier = list(changed)
                while frontier:
                    linked = coupled[frontier.pop()] - changed
                    changed.update(linked)
                    frontier.extend(linked)
            for a in changed:
                self.route_versions[a] = self.state_version
            self.owners = next_owners
        self.view = next_view
        self.ticks = self.view["ticks"]
        self.incumbent()

    def rounds_exhausted(self):
        return self.round_limit is not None and self.round >= self.round_limit

    def ready(self):
        while self.active():
            if self.phase == "remove":
                if self.rounds_exhausted() or not self.movable():
                    self.stop_reason = "round_limit" if self.rounds_exhausted() else "no_movable_ticket"
                    return False
                return True
            if self.available():
                return True
            if self.phase == "construct":
                v = self.view
                self.initial = {"ns": self.spent_ns(), "score": v["score"], "routes": v["routes"], "unassigned": v["unassigned"]}
                reason = "search_start"
            else:
                self.round += 1
                reason = "interval"
                if self.rounds_exhausted():
                    self.stop_reason = "round_limit"
                    return False
                self.update(self.bridge.call("restart"))
            self.phase, self.phase_moves = "remove", 0
            if self.round % self.cfg["policy"]["refresh_rounds"] == 0:
                self.refresh(reason)
        return False

    def learned(self):
        return self.roles[0 if self.phase == "construct" else 1]

    def inference(self):
        if self.cache is None:
            minimum = self.cfg["measurement"]["min_context_ms"] * 1000
            if self.deadline is not None and self.budget()["us"] < minimum:
                self.stop_reason = "insufficient_context_time"
                return None
            if self.case is None:
                started = monotonic_ns()
                self.case = self.model.prepare(self.scene, self.static)
                self.metrics["static_features_ns"] += monotonic_ns() - started
            self.cache = self.model.context(self.case, self.context, self.ablation, self.metrics)
        if not self.active():
            return None
        return self.model.step(self.case, self.dynamic(), self.cache, self.metrics)

    def slots(self, task):
        result = self.bridge.call("slots", task=task, **self.budget())
        self.ticks = result["ticks"]
        return result

    def proposal(self, forced=None):
        learned = self.learned() and forced is None
        frame = self.inference() if learned else None
        if learned and frame is None:
            return None, None, {"status": self.stop_reason}
        if self.phase == "remove":
            movable = self.movable()
            counts = counts_for(len(movable), self.cfg["policy"]["remove_counts"])
            if forced is not None:
                action = forced
            elif learned:
                action = {"kind": "remove", "tasks": frame.remove(movable, counts)}
            else:
                action = {"kind": "remove", "tasks": sorted(self.rng.sample(movable, self.rng.choice(counts)))}
            return action, None, {"movable": movable, "counts": counts}

        available = self.available()
        task = forced["task"] if forced is not None else frame.task(available) if learned else available[0]
        reply = self.slots(task)
        options = reply["slots"]
        meta = {"task": task, "available": available, "improving_slots": len(options), "evaluated": reply["evaluated"],
                "status": reply["status"], "complete": reply["complete"], "cutoff": reply["reason"],
                "cyclic_trial": reply["cyclic_trial"], "revision": reply["revision"], "request_id": reply["request_id"]}
        if not reply["complete"] and (not options or not self.active()):
            self.stop_reason = "deadline" if reply["reason"] == "deadline" else "engine_limit"
            return None, options, meta
        if not options:
            return None, options, meta
        slot = frame.insert(task, options) if learned else options[0]
        return forced if forced is not None else kind_insert(task, slot), options, meta

    def step(self, forced=None):
        start = monotonic_ns()
        action, options, masks = self.proposal(forced)
        result = None
        learned = self.learned() and forced is None
        if action is None:
            status = self.stop_reason or "no_candidate"
            if "task" in masks and self.stop_reason is None and masks["complete"]:
                self.mark_failure(masks["task"], masks)
            failure = self.blocked.get(masks.get("task"))
            result = {"action": None, "before": self.view["score"], "after": self.view["score"], "status": status,
                      "reason": failure["reason"] if failure and status == "no_candidate" else status, "ticks": self.ticks}
        else:
            result = self.bridge.call("act", action=action, commit=True, improve=action["kind"] == "insert",
                                      revision=masks.get("revision"), request_id=masks.get("request_id"), **self.budget())
            self.ticks = result["ticks"]
            if result["status"] == "committed":
                self.blocked.pop(action.get("task"), None)
                self.update()
            elif result["status"] == "budget_exhausted":
                self.stop_reason = "deadline" if self.deadline is not None else "engine_limit"
            elif forced is not None or action["kind"] == "remove":
                raise RuntimeError(f"unexpected action feedback: {result}")
            elif masks.get("complete") and result["status"] != "stale":
                self.mark_failure(action["task"], masks)
        self.recent = [*(i - j for i, j in zip(result["after"], result["before"])), int(result["status"] == "committed")]
        if self.trace is not None:
            self.trace.append({**result, "phase": self.phase, "round": self.round, "context": self.refreshes,
                               "model": learned, "masks": masks, "ns": self.spent_ns(), "decision_ns": monotonic_ns() - start})
        if action is not None and action["kind"] == "remove" and result["status"] == "committed":
            self.phase, self.phase_moves = "repair", 0
            self.reset_order()
        else:
            self.phase_moves += 1
        return result, options

    def finish(self):
        terminal = self.bridge.call("finish", version=self.scene["version"])
        return {"terminal": terminal, "history": self.history, "initial": self.initial, "first_ns": self.first,
                "partial_initial": None if self.initial is not None else {"routes": self.view["routes"], "score": self.view["score"]},
                "rounds": self.round, "termination": self.stop_reason, "metrics": dict(self.metrics)}

    def run(self, hook=None):
        while self.ready():
            if hook is not None:
                hook(self)
            self.step()
        return self.finish()

    def snapshot(self):
        return copy.deepcopy({"engine": self.bridge.call("snapshot"), "view": self.view, "rng": self.rng.getstate(),
                              "roles": self.roles, "rule": self.rule, "order": self.order, "blocked": sorted(self.blocked),
                              "failures": self.blocked, "route_versions": self.route_versions,
                              "state_version": self.state_version, "cycle_version": self.cycle_version,
                              "context": self.context, "refreshes": self.refreshes, "phase": self.phase, "round": self.round,
                              "phase_moves": self.phase_moves, "recent": self.recent, "limit": self.limit,
                              "round_limit": self.round_limit, "initial": self.initial, "first": self.first,
                              "stop_reason": self.stop_reason})

    def restore(self, snapshot, cache=None):
        self.bridge.call("restore", state=snapshot["engine"])
        self.rng.setstate(as_tuple(snapshot["rng"]))
        for key in ("view", "roles", "rule", "order", "context", "refreshes", "phase", "round", "phase_moves",
                    "recent", "limit", "round_limit", "initial", "first", "stop_reason"):
            setattr(self, key, snapshot[key])
        self.owners = self.assignments(self.view)
        self.route_versions = snapshot.get("route_versions", [0] * len(self.view["routes"]))
        self.state_version = snapshot.get("state_version", 0)
        self.cycle_version = snapshot.get("cycle_version", 0)
        self.blocked = {int(t): {**failure, "version": as_tuple(failure["version"])}
                        for t, failure in snapshot.get("failures", {}).items()}
        if "failures" not in snapshot:
            for t in snapshot["blocked"]:
                self.mark_failure(t, {})
        self.ticks = snapshot["engine"]["ticks"]
        self.cache = cache
