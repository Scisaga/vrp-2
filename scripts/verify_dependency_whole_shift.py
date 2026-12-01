"""Check engine-validated global hints, reordered indices and the static boundary."""

from random import Random
from time import monotonic_ns

import numpy as np

from vrp2.bridge import Bridge, BridgeError
from vrp2.dependency_scenes import permute_frozen
from vrp2.dependency_verify import toy
from vrp2.scenes import inverse
from vrp2.shift_features import shift_features
from vrp2.whole_shift import construct


def data():
    req = toy(6, agents=3)
    p = req["problem"]
    for i, a in enumerate(p["agents"]):
        a["skills"] = ["prep" if i == 0 else "cold"]
    for i, t in enumerate(p["tickets"]):
        t["skillsRequired"] = ["prep" if i in (0, 3) else "cold"]
        if i in (2, 5):
            t.update(type=1, demand=["2", "4"])
    p["precedences"] = [{"first": a, "second": b} for a, b in ((0, 1), (1, 2), (3, 4), (4, 5))]
    p["relatedPairs"] = [{"first": a, "second": b} for a, b in ((1, 2), (4, 5))]
    p["weights"]["agentSkillsAccordWithTicketSkills"] = {"hard": "1"}
    return req


def run(bridge, request, version, hints):
    static = bridge.call("load_frozen", request=request, version=version)
    features = shift_features(request, static)
    assert features["allowed"].tolist() == [[False, True, True], [False, True, True]]
    bridge.call("joint_begin", seed=271)
    seeded = construct(bridge, version, 271, monotonic_ns() + 1_000_000_000, hints)
    assert seeded["deliverable"]
    final = bridge.call("finish", version=version)
    assert final["oracle_ok"] and final["deliverable"] and final["score"][0] == 0
    bridge.call("close")
    return final["routes"], features


def main():
    request = data()
    hints = {"preparation": [3, 0], "vehicles": [[1, [2, 1]], [4, [1, 2]]]}
    with Bridge() as bridge:
        first, features = run(bridge, request, "whole", hints)
        assert set(first[2]) == {1, 2} and set(first[1]) == {4, 5}
        reversed_hints = {**hints, "vehicles": [[1, [1, 2]], [4, [2, 1]]]}
        second, _ = run(bridge, request, "whole-second", reversed_hints)
        assert set(second[1]) == {1, 2} and set(second[2]) == {4, 5}
        permuted, order = permute_frozen({"version": "map", "frozen_request": request}, Random(37))
        tickets, agents = inverse(order["tickets"]), inverse(order["agents"])
        moved = {"preparation": [tickets[t] for t in hints["preparation"]],
                 "vehicles": [[tickets[t], [agents[a] for a in options]] for t, options in hints["vehicles"]]}
        out, mapped = run(bridge, permuted["frozen_request"], permuted["version"], moved)
        assert [{order["tickets"][t] for t in r} for r in out] == [set(first[a]) for a in order["agents"]]
        for key in ("batch", "prep", "resource", "pairs", "allowed", "links"):
            np.testing.assert_array_equal(features[key], mapped[key])

        live = data()
        live["problem"]["execution"] = {}
        bridge.call("load_frozen", request=live, version="live")
        bridge.call("joint_begin", seed=271)
        try:
            construct(bridge, "live", 271, monotonic_ns() + 1_000_000_000, hints)
        except BridgeError as error:
            assert "static" in str(error)
        else:
            raise AssertionError("accepted a whole-shift seed on an execution snapshot")
        bridge.call("close")
    print("pass: model hint branch changes, atomic fresh seed, paired index permutation and execution guard")


if __name__ == "__main__":
    main()
