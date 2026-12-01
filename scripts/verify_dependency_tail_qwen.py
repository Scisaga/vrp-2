"""Targeted replay of partial groups, source removal and version checks."""

from random import Random
from time import monotonic_ns

from vrp2 import tail_decision as td
from vrp2.bridge import Bridge, BridgeError
from vrp2.dependency_scenes import permute_frozen
from vrp2.dependency_verify import toy


def instance(*, flexible=False, active=False, room=False):
    req = toy(9, agents=4)
    p = req["problem"]
    skills = (["X", "Y"], ["Y", "Z", "X"] if flexible else ["Y", "Z"], ["Z"], ["prep"])
    for i, agent in enumerate(p["agents"]):
        agent["skills"] = skills[i]
        agent["capacity"] = ["20", "20"] if flexible and i == 1 else ["9", "10"]
    # The first vehicle's capacity is binding in volume only, so dropping a
    # dimension from the preliminary filter would admit a direct arrival.
    p["agents"][0]["capacity"] = ["20", "20" if room else "10"]
    for t, k in enumerate(("prep", "X", "X", "X", "Y", "Y", "Z", "Z", "prep")):
        p["tickets"][t]["skillsRequired"] = [k]
    for t, demand in ((2, (3, 5)), (3, (3, 5)), (5, (4, 2)), (7, (6, 7))):
        p["tickets"][t].update(type="TICKET_TYPE_DELIVERY", demand=list(map(str, demand)))
    p["relatedPairs"] = [{"first": a, "second": b} for a, b in ((1, 2), (1, 3), (4, 5), (6, 7))]
    p["precedences"] = [{"first": a, "second": b} for a, b in
                        ((0, 1), (1, 2), (1, 3), (4, 5), (6, 7), (2, 8))]
    p["weights"]["agentSkillsAccordWithTicketSkills"] = {"hard": "1"}
    if active:
        p["execution"] = {}
    req["initialSolution"] = {"routes": [{"agent": a, "tickets": r}
                                        for a, r in ((0, [1, 2, 4, 5]), (1, [6, 7]), (3, [0, 8]))]}
    return req


def menu(bridge, version):
    return td.menu_for(bridge, version, monotonic_ns() + 1_000_000_000, {"menu": 192})


def start(bridge, version, **fields):
    bridge.call("load_frozen", version=version, request=instance(**fields))
    bridge.call("joint_begin", seed=271)
    return menu(bridge, version)


def trial(bridge, version, selection, candidate, work=8):
    return td.execute(bridge, version, selection, [candidate], monotonic_ns() + 1_000_000_000, work)


def main():
    with Bridge() as bridge:
        case = start(bridge, "three")
        assert case["coverage"]["partial"] == case["coverage"]["partial_entered"] == 1
        assert case["coverage"]["paid_trials"] == 0 and case["coverage"]["capacity"] > 0
        assert not any(c["mode"] == "home" for c in case["candidates"])
        target = next(c for c in case["candidates"] if len(c["moves"]) == 3)
        assert target["mode"] == "home_exchange" and target["missing"] == 1
        assert [m["to"] for m in target["moves"]] == [0, 1, 2]
        before = bridge.call("snapshot")
        context = td.context_for(bridge, "three", case, monotonic_ns() + 1_000_000_000)
        jobs = {j["id"]: j for j in context["tickets"]}
        assert jobs[0]["scheduled"] and jobs[2]["succ"] == [8] and jobs[8]["scheduled"]
        assert trial(bridge, "three", case, target["id"], work=2)["stop"] == "evaluation_limit"
        assert td.state_hash(before) == td.state_hash(bridge.call("snapshot"))
        try:
            trial(bridge, "outdated", case, target["id"])
        except BridgeError as exc:
            assert "version" in str(exc)
        else:
            raise AssertionError("other request version was accepted")
        moved = trial(bridge, "three", case, target["id"], work=4)
        assert moved["deliverable"] and moved["work"] == 4
        result = bridge.call("finish", version="three")
        assert result["deliverable"] and result["score"][0] == 0
        assert [set(r) for r in result["routes"]] == [{1, 2, 3}, {4, 5}, {6, 7}, {0, 8}]
        assert bridge.call("tail_execute", version="three", **td.stamp(case), order=[target["id"]])["status"] == "stale"
        bridge.call("restore", state=before)
        replay = menu(bridge, "three")
        assert td.candidate_hash(case) == td.candidate_hash(replay)
        assert trial(bridge, "three", replay, target["id"])["deliverable"]
        assert bridge.call("finish", version="three")["routes"] == result["routes"]
        bridge.call("close")

        case = start(bridge, "transfer", flexible=True)
        move = next(c for c in case["candidates"] if c["mode"] == "relocate" and len(c["moves"]) == 1)
        assert trial(bridge, "transfer", case, move["id"])["deliverable"]
        result = bridge.call("finish", version="transfer")
        assert set(result["routes"][0]) == {4, 5} and set(result["routes"][1]) == {1, 2, 3, 6, 7}
        bridge.call("close")

        case = start(bridge, "home", room=True)
        home = next(c for c in case["candidates"] if c["mode"] == "home")
        assert trial(bridge, "home", case, home["id"], work=2)["deliverable"]
        result = bridge.call("finish", version="home")
        assert [set(r) for r in result["routes"]] == [{1, 2, 3, 4, 5}, {6, 7}, set(), {0, 8}]
        bridge.call("close")

        permuted, order = permute_frozen({"frozen_request": instance(), "version": "map"}, Random(37))
        version = permuted["version"]
        bridge.call("load_frozen", version=version, request=permuted["frozen_request"])
        bridge.call("joint_begin", seed=271)
        case = menu(bridge, version)
        choice = next(c for c in case["candidates"] if c["mode"] == "home_exchange" and len(c["moves"]) == 3)
        assert trial(bridge, version, case, choice["id"])["deliverable"]
        result = bridge.call("finish", version=version)
        expect = [{1, 2, 3}, {4, 5}, {6, 7}, {0, 8}]
        assert [{order["tickets"][t] for t in stops} for stops in result["routes"]] == [
            expect[a] for a in order["agents"]]
        bridge.call("close")

        case = start(bridge, "execution", active=True)
        assert not case["candidates"] and case["coverage"]["execution"] == 1
        bridge.call("close")
    print("pass: partial three-car membership, both capacity dimensions, external dependency, exact work cap, rollback and stale IDs")


if __name__ == "__main__":
    main()
