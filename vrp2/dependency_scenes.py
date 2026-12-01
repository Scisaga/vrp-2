"""Independent cold-chain shifts on the city benchmark's frozen OSM matrices."""

import random
import sys
from collections import Counter
from copy import deepcopy
from hashlib import sha256

from scripts.historical_replay import anonymize, check_private_fields

from .bridge import Bridge
from .io import ENGINE, digest, read, write

GENERATOR = "city-cold-independent-v1"


def city_benchmark():
    sys.path.insert(0, str(ENGINE / "benchmarks"))
    from city_industry import tighten
    from city_industry_cases import Builder, CityRoads
    return Builder, CityRoads, tighten


def build_shift(builder_class, roads, count, seed, name):
    class ColdBuilder(builder_class):
        def agent(self, role, base, slot, count):
            super().agent(role, base, slot, count)
            agent = self.agents[-1]
            agent["qualificationLevels"][role] = 2 if slot == 0 or self.rng.random() < .23 else 1
            agent["startTime"] = str(7 * 3600 + self.rng.randrange(10, 51, 5) * 60)

        def cold(self, base, shared, locations):
            depot = self.roads.bases[base]
            inspections, preparations, vans = (1 + (self.rng.random() < rate) for rate in (.22, .22, .22))
            inspect = self.ticket(depot, "inspect", base, shared, 0, self.rng.randint(5, 9), grade=inspections)
            prepare = self.ticket(depot, "prepare", base, shared, 0, self.rng.randint(5, 9), grade=preparations)
            release = self.ticket(depot, "cold", base, shared, 0, 7, grade=vans)
            self.link(inspect, release)
            self.link(prepare, release)
            deliveries = []
            for point in locations:
                demand = self.rng.randint(45, 125), self.rng.randint(150, 480)
                task = self.ticket(point, "cold", base, shared, 1, self.rng.randint(6, 11), demand, vans)
                deliveries.append(task)
                self.link(release, task, same=True)
            self.slot(self.owner("inspect", base, inspections), 0, inspect)
            self.slot(self.owner("prepare", base, preparations), 0, prepare)
            self.slot(self.owner("cold", base, vans), 0, release, *deliveries)
            return inspect, prepare, release, *deliveries

    rng = random.Random(seed)
    bases = len(roads.bases)
    counts = Counter()
    points = {group: list(roads.by_group[group][1:]) for group in roads.groups}
    for group in points:
        rng.shuffle(points[group])
    weights = {group: rng.uniform(.78, 1.24) for group in points}
    groups = []
    for _ in range(count):
        available = [g for g in points if counts[g] * 4 + 4 <= len(points[g])]
        group = min(available, key=lambda g: (counts[g] + rng.random()) / weights[g])
        counts[group] += 1
        groups.append(group)
    rng.shuffle(groups)
    full = count == 120
    roles = {"inspect": 12 if full else max(bases, round(count * .1)),
             "prepare": 12 if full else max(bases, round(count * .1)),
             "cold": 76 if full else max(bases, round(count * .63))}
    builder = ColdBuilder(name, roads, counts, roles, seed)
    shared = {g for g, _, _ in builder.alternatives}
    previous = []
    for group in groups:
        sites = [points[group].pop() for _ in range(4)]
        batch = builder.cold(builder.primary[group], group if group in shared and rng.random() < .23 else None, sites)
        if previous and rng.random() < .21:
            source = rng.choice(previous[-7:])
            builder.link(source[rng.randrange(2)], batch[2])
        previous.append(batch)
    routes = builder.ordered_routes()
    builder.roads.freeze(builder.problem, builder.agents, builder.tickets)
    return {"problem": builder.problem, "options": {"threads": 1}}, routes


def offline_verify(bridge, request, routes, version):
    with_routes = {**request, "initialSolution": routes}
    bridge.call("load_frozen", version=version, request=with_routes)
    view = bridge.call("view")
    proof = bridge.call("verify", version=version, routes=view["routes"], score=view["score"])
    bridge.call("close")
    timing = {"routes": [{"agent": a, "endTime": detail["end"], "peakLoad": detail["peak"],
                          "stops": [{"ticket": t, "start": stop[1], "end": stop[2]}
                                    for t, stop in zip(route, detail["stops"])]}
                         for a, (route, detail) in enumerate(zip(view["routes"], view["details"])) if route]}
    return proof, timing


def generate(run, cfg, road_dir):
    builder, road_class, tighten = city_benchmark()
    city_cfg = read(ENGINE / "benchmarks/city_industry.json")
    groups = {key: [] for key in ("train", "validation", "test")}
    with Bridge() as bridge:
        for city_index, city in enumerate(cfg["cities"]):
            roads = {}
            directory = road_dir / city
            info = read(directory / "points.json")
            raw = (directory / "roads.u32le").read_bytes()
            source = digest([digest(info), sha256(raw).hexdigest()])
            for split_index, split in enumerate(groups):
                batches = (cfg[f"{split}_batches"] if split != "test"
                           else [120] * cfg["test_roots_per_city"])
                for root, count in enumerate(batches):
                    small = count <= 16
                    if small not in roads:
                        roads[small] = road_class(info["locations"], raw, city_cfg["cities"][city]["bases"], small)
                    key = f"{city}-{split}-{root:02d}"
                    seed = int(digest([GENERATOR, cfg["seed"], city, split, root])[:16], 16)
                    request, witnesses = build_shift(builder, roads[small], count, seed, key)
                    alias = f"H{city_index * 1000 + split_index * 100 + root:04d}"
                    request = anonymize(request, alias)
                    check_private_fields(request)
                    evidence = []
                    for i, witness in enumerate(witnesses):
                        proof, timing = offline_verify(bridge, request, witness, key)
                        if proof["deliverable"]:
                            evidence.append((i, timing))
                    if not evidence or evidence[0][0] != 0:
                        raise ValueError(f"independent shift lacks its primary construction certificate: {key}")
                    tighten(request, [timing for _, timing in evidence], "combined")
                    verified = []
                    for i, _ in evidence:
                        proof, _ = offline_verify(bridge, request, witnesses[i], key)
                        if not proof["deliverable"]:
                            raise ValueError(f"tightened witness failed independent score: {key}")
                        verified.append({"routes": proof["routes"], "score": proof["score"]})
                    version = digest(request)
                    path = f"scenes/{key}.json.gz"
                    certificate = {"version": version, "generator": GENERATOR, "witnesses": verified}
                    write(run / "certificates" / f"{key}.json.gz", certificate)
                    write(run / path, {"version": version, "frozen_request": request})
                    problem = request["problem"]
                    groups[split].append({"key": key, "file": path, "city": city, "seed": seed, "batches": count,
                        "version": version, "certificate_sha256": digest(certificate), "coverage": {
                            "tickets": len(problem["tickets"]), "resources": len(problem["agents"]),
                            "bases": len(roads[small].bases), "precedences": len(problem["precedences"]),
                            "same_agent_pairs": len(problem["relatedPairs"]), "road_sha256": source}})
                    print(f"certified {key} ({count} batches)", flush=True)
    split = {"generator": GENERATOR, "seed": cfg["seed"], "groups": groups}
    write(run / "split.json", split)
    return split


def permute_frozen(scene, rng):
    """Permute every index-bearing member of the generated frozen contract."""
    from array import array
    from base64 import b64decode, b64encode

    from .scenes import inverse

    changed = deepcopy(scene)
    req = changed["frozen_request"]
    p = req["problem"]
    orders = {}
    for name in ("tickets", "agents", "locations"):
        rows = p[name]
        order = list(range(len(rows)))
        rng.shuffle(order)
        p[name] = [rows[i] for i in order]
        orders[name] = order
    tickets, agents, locations = (inverse(orders[key]) for key in ("tickets", "agents", "locations"))
    for ticket in p["tickets"]:
        ticket["location"] = locations[int(ticket.get("location", 0))]
        if "originalAgent" in ticket:
            ticket["originalAgent"] = agents[int(ticket["originalAgent"])]
    for agent in p["agents"]:
        for field in ("startLocation", "endLocation"):
            agent[field] = locations[int(agent.get(field, 0))]
    for field in ("precedences", "relatedPairs"):
        for pair in p.get(field, []):
            for end in ("first", "second"):
                pair[end] = tickets[int(pair.get(end, 0))]
    for route in req.get("initialSolution", {}).get("routes", []):
        route["agent"] = agents[int(route.get("agent", 0))]
        route["tickets"] = [tickets[int(t)] for t in route.get("tickets", [])]
    execution = p.get("execution", {})
    for route in execution.get("routes", []):
        route["agent"] = agents[int(route.get("agent", 0))]
        route["lockedPrefix"] = [tickets[int(t)] for t in route.get("lockedPrefix", [])]
    for guard in execution.get("tickets", []):
        guard["ticket"] = tickets[int(guard.get("ticket", 0))]
        if "onlyAgent" in guard:
            guard["onlyAgent"] = agents[int(guard["onlyAgent"])]
        if "loadBefore" in guard:
            guard["loadBefore"] = tickets[int(guard["loadBefore"])]
    for past in execution.get("pastDependencies", []):
        past["ticket"] = tickets[int(past.get("ticket", 0))]
        past["agent"] = agents[int(past.get("agent", 0))]
    for matrix in p["matrices"]:
        for field, code in (("durations", "I"), ("distances", "I"), ("sources", "B")):
            if not matrix.get(field):
                continue
            entries = array(code)
            entries.frombytes(b64decode(matrix[field]))
            n = len(locations)
            updated = array(code, (entries[i * n + j] for i in orders["locations"] for j in orders["locations"]))
            matrix[field] = b64encode(updated.tobytes()).decode()
    changed["version"] = digest(req)
    return changed, orders
