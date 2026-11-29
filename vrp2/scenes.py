"""生成有可验证构造方案的合成问题，并同步重排工单、资源和地点。"""

import copy
import math
import random

from .bridge import Bridge
from .io import digest, read, write

UNREACHABLE = 2**32 - 1
GENERATOR = "directed-planted-routes-v1"
FAMILIES = ("clustered", "tight", "scarce", "mixed", "tight", "clustered", "scarce", "shortage")


def inverse(permutation):
    result = [0] * len(permutation)
    for new, old in enumerate(permutation):
        result[old] = new
    return result


def order(scene, rng):
    def shuffled(items):
        result = list(range(len(items)))
        rng.shuffle(result)
        return result

    return {key: shuffled(scene[key]) for key in ("tickets", "agents", "locations")}


def permute(scene, mapping):
    changed = copy.deepcopy(scene)
    ts, ag, loc = (mapping[key] for key in ("tickets", "agents", "locations"))
    old_t, old_a, old_l = inverse(ts), inverse(ag), inverse(loc)
    changed["locations"] = [scene["locations"][i] for i in loc]
    changed["tickets"] = [changed["tickets"][i] for i in ts]
    changed["agents"] = [changed["agents"][i] for i in ag]
    for t in changed["tickets"]:
        t["location"] = old_l[t["location"]]
        if t["original"] is not None:
            t["original"] = old_a[t["original"]]
    for a in changed["agents"]:
        a["start"] = old_l[a["start"]]
        a["end"] = old_l[a["end"]]
    for m in changed["matrices"]:
        n = m["n"]
        for key in ("duration", "distance"):
            m[key] = [m[key][i * n + j] for i in loc for j in loc]
    for field in ("initial", "witness"):
        if changed[field] is not None:
            changed[field] = [[old_t[t] for t in scene[field][a]] for a in ag]
    if changed.get("execution"):
        for route in changed["execution"]["routes"]:
            route["agent"] = old_a[route["agent"]]
            route["prefix"] = [old_t[t] for t in route["prefix"]]
        changed["execution"]["tickets"] = [[old_t[t], old_a[a]] for t, a in changed["execution"]["tickets"]]
    changed["version"] = f"{scene['version']}.{digest(mapping)[:12]}"
    return changed


def make_scene(group, size, family, seed):
    rng = random.Random(seed)
    n_agents = max(2, size // 8)
    centres = [(rng.randint(1800, 8200), rng.randint(1800, 8200)) for _ in range(n_agents)]
    loc = list(centres)
    agents, tickets = [], []
    routes = [[] for _ in centres]
    alternative = {"scarce": 0.22, "mixed": 0.46}.get(family, 0.72)
    spread = 800 if family == "clustered" else 2200
    for a in range(n_agents):
        skills = [a % 3] + [s for s in range(3) if s != a % 3 and rng.random() < alternative]
        # 起终点可以不同，资源通过自己的矩阵配置访问全部地点。
        loc.append((centres[a][0] + 220, centres[a][1] - 240))
        agents.append({"id": f"R{a:02}", "start": a, "end": len(loc) - 1, "shift": [rng.randrange(0, 241, 60), 0],
                       "capacity": 0, "skills": sorted(skills), "matrix": a % 2})
    for t in range(size):
        a = t % n_agents
        previous = routes[a][-1] if routes[a] else None
        if previous is not None and rng.random() < 0.13:
            location = tickets[previous]["location"]
        else:
            x, y = centres[a]
            if family == "mixed" and rng.random() < 0.35:
                x, y = rng.choice(centres)
            loc.append((x + rng.randint(-spread, spread), y + rng.randint(-spread, spread)))
            location = len(loc) - 1
        skill = rng.choice(agents[a]["skills"])
        tickets.append({"id": f"T{t:03}", "location": location, "demand": rng.randint(1, 6),
                        "duration": rng.randrange(180, 541, 30), "window": [],
                        "skills": [skill] if rng.random() < 0.85 else [], "pinned": False, "original": None})
        routes[a].append(t)

    must_reach = [set(), set()]
    for a, route in enumerate(routes):
        depot = agents[a]
        path = [depot["start"], *(tickets[t]["location"] for t in route), depot["end"]]
        must_reach[depot["matrix"]].update(zip(path, path[1:]))

    matrices = []
    n = len(loc)
    for m in range(2):
        time, distance = [], []
        for i, (x, y) in enumerate(loc):
            for j, (u, v) in enumerate(loc):
                if i == j:
                    time.append(0)
                    distance.append(0)
                elif (i, j) not in must_reach[m] and rng.random() < 0.014:
                    time.append(UNREACHABLE)
                    distance.append(UNREACHABLE)
                else:
                    metres = int(math.hypot(x - u, y - v) * rng.uniform(1.00, 1.27)) + 25
                    stress = 1.12 if (u > x) == (m == 0) else 0.89
                    distance.append(metres)
                    time.append(int(metres / (10 + 4 * m) * stress) + rng.randint(25, 75))
        matrices.append({"n": n, "duration": time, "distance": distance})

    for a, route in enumerate(routes):
        depot = agents[a]
        total = sum(tickets[t]["demand"] for t in route)
        depot["capacity"] = max(1, total // 2) if family == "shortage" else total + rng.randint(1, 6)
        time = depot["shift"][0]
        previous = depot["start"]
        matrix = matrices[depot["matrix"]]["duration"]
        for t in route:
            ticket = tickets[t]
            time += matrix[previous * n + ticket["location"]]
            spread = {"tight": 340, "clustered": 1200, "mixed": 850, "scarce": 700}.get(family, 900)
            ticket["window"] = [max(0, time - rng.randint(100, spread)), time + rng.randint(80, spread)]
            time += ticket["duration"]
            previous = ticket["location"]
        time += matrix[previous * n + depot["end"]]
        depot["shift"][1] = time + rng.randint(900, 2700)

    initial, execution = None, None
    if family == "protected":
        first, second = routes[0][:2]
        for t in (first, second):
            tickets[t]["pinned"] = True
            tickets[t]["original"] = 0
        initial = [[first, second, routes[0][2]], *[[] for _ in routes[1:]]]
        execution = {"routes": [{"agent": a, "prefix": [first] if a == 0 else [],
                                 "load": sum(tickets[t]["demand"] for t in route)}
                                for a, route in enumerate(routes)], "tickets": [[first, 0]]}
    params = {"generator": GENERATOR, "family": family, "seed": seed, "tasks": size, "resources": n_agents,
              "extra_skill_probability": alternative, "unreachable_probability": 0.014,
              "capacity_shortage": family == "shortage"}
    scene = {"group": group, "version": f"{group}-{digest(params)[:12]}", "parameters": params,
             "tickets": tickets, "agents": agents, "locations": loc, "matrices": matrices,
             "initial": initial, "execution": execution, "witness": None if family == "shortage" else routes,
             "weights": {"ticket_start_service_time_match_expected": [1, 0, 0], "agent_shift_overtime": [1, 0, 0],
                         "minimize_travel_distance": [0, 0, 1]}}
    return permute(scene, order(scene, rng))


def engine_payload(scene):
    # 已知可行的生成证据只用于审计，策略与原生求解都只接收初始方案。
    return {key: scene[key] for key in ("version", "tickets", "agents", "matrices", "weights", "initial", "execution")}


def open_scene(bridge, scene):
    if "frozen_request" in scene:
        return bridge.call("load_frozen", version=scene["version"], request=scene["frozen_request"])
    return bridge.call("load", scene=engine_payload(scene))


def generate(run, cfg):
    manifest = {"generator": GENERATOR, "seed": cfg["seed"], "groups": {}}
    with Bridge() as bridge:
        index = 0
        for split in ("train", "validation", "test", "protected"):
            n = cfg["splits"][split]
            groups = []
            for i in range(n):
                family = "protected" if split == "protected" else FAMILIES[i % len(FAMILIES)]
                size = cfg["tasks"] if split != "protected" else min(cfg["tasks"], 24)
                key = f"{split}-{i:04d}"
                seed = cfg["seed"] + index * 1009
                index += 1
                path = run / "scenes" / f"{key}.json.gz"
                scene = make_scene(key, size, family, seed)
                sha = digest(scene)
                if path.exists() and digest(read(path)) != sha:
                    raise ValueError(f"generated scene hash mismatch: {key}")
                bridge.call("load", scene=engine_payload(scene))
                if scene["witness"] is not None:
                    verified = bridge.call("verify", version=scene["version"], routes=scene["witness"])
                    if not verified["deliverable"]:
                        raise ValueError(f"invalid planted route: {key}: {verified}")
                    certificate = {"witness_score": verified["score"], "oracle_ok": True}
                else:
                    capacity = sum(a["capacity"] for a in scene["agents"])
                    demand = sum(t["demand"] for t in scene["tickets"])
                    assert capacity < demand
                    certificate = {"total_capacity": capacity, "total_demand": demand}
                bridge.call("close")
                if not path.exists():
                    write(path, scene)
                groups.append({"key": key, "file": f"scenes/{key}.json.gz", "sha256": sha, "family": family,
                               "seed": seed, "tasks": size, **certificate})
            manifest["groups"][split] = groups
    write(run / "split.json", manifest)
    return manifest
