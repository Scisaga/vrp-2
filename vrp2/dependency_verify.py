"""Executable checks for dependency retry, atomic edits and frozen index mapping."""

import argparse
import random
from base64 import b64encode
from pathlib import Path
from time import monotonic_ns

from .bridge import Bridge
from .dependency import construct, execute, menu
from .dependency_scenes import permute_frozen
from .episode import Episode
from .io import ROOT, read, write
from .scenes import inverse
from .verify import act, validate


def toy(n=5, *, agents=3):
    road = b64encode(bytes(4)).decode()
    return {"problem": {
        "locations": [{"id": "L"}], "matrices": [{"durations": road, "distances": road}],
        "capacityDimensions": [{"name": "weight"}, {"name": "volume"}],
        "agents": [{"id": f"A{a}", "startTime": str(40 if a == 3 else 0),
                    "endTime": "1000", "capacity": ["10", "12"]} for a in range(agents)],
        "tickets": [{"id": f"T{t}", "duration": "10", "latestStart": "900", "latestEnd": "950"}
                    for t in range(n)],
        "weights": {key: {"hard": "1"} for key in ("agentCapacity", "relationTicketsSameAgent",
                                                   "refTicketAfterDepTicket", "ticketUnassigned")},
    }}


def retry(bridge):
    req = toy(3, agents=2)
    req["problem"]["precedences"] = [{"first": 0, "second": 2}, {"first": 1, "second": 2}]
    scene = {"version": "retry", "frozen_request": req,
             "tickets": [{"pinned": False, "window": [0, 900]} for _ in range(3)], "execution": None}
    ep = Episode(bridge, scene, read(ROOT / "configs/debug.json"), 42, rounds=0)
    ep.order = [2, 0, 1]
    failed, _ = ep.step()
    assert failed["reason"] == "precedence_not_ready" and ep.available() == [0, 1]
    root = ep.snapshot()
    result = ep.run()
    assert result["terminal"]["deliverable"] and result["metrics"]["reopened_tasks"] >= 1
    ep.restore(root)
    assert ep.available() == [0, 1] and ep.run()["terminal"]["routes"] == result["terminal"]["routes"]
    bridge.call("close")

    bridge.call("load_frozen", request=req, version="slots")
    partial = bridge.call("slots", task=0, limit=1)
    assert partial["complete"] is False and partial["reason"] == "evaluation_limit"
    assert len(partial["slots"]) == 1 and partial["evaluated"] == 1
    chosen = partial["slots"][0]
    action = {"kind": "insert", "task": 0, "agent": chosen[0], "at": chosen[1]}
    assert bridge.call("act", action=action, commit=True, improve=True,
                       revision=partial["revision"])["status"] == "committed"
    assert bridge.call("act", action=action, commit=True, improve=True,
                       revision=partial["revision"])["status"] == "stale"
    bridge.call("close")


def atomic(bridge):
    req = toy(agents=4)
    p = req["problem"]
    p["precedences"] = [{"first": 0, "second": 2}, {"first": 1, "second": 2}, {"first": 2, "second": 3}]
    p["relatedPairs"] = [{"first": 2, "second": 3}]
    bridge.call("load_frozen", request=req, version="parallel")
    assert act(bridge, {"kind": "insert", "task": 2, "agent": 2, "at": 0}, improve=True)["status"] == "rejected"
    snapshot = bridge.call("snapshot")
    tx = {"kind": "transaction", "routes": [[0, [0]], [1, [1]], [2, [2, 4, 3]]]}
    trial = act(bridge, tx, commit=False)
    assert trial["status"] == "trial" and trial["proposed"][0] == 0 and bridge.call("view")["unassigned"] == 5
    assert act(bridge, tx, improve=True)["after"] == trial["proposed"]
    route, premove = bridge.call("view"), bridge.call("snapshot")
    assert route["details"][0]["stops"][0][1] == route["details"][1]["stops"][0][1] == 0
    assert route["details"][2]["stops"][0][1] == 10
    assert bridge.call("verify", version="parallel", routes=route["routes"], score=route["score"])["deliverable"]
    assert act(bridge, {"kind": "transaction", "routes": [[2, [2, 0, 3, 4]]]})["reason"] == "source_route_missing"
    assert act(bridge, {"kind": "transaction", "routes": [[0, [0]], [2, [2, 0, 3, 4]]]})["reason"] == "duplicate_ticket"
    move = {"kind": "transaction", "routes": [[0, []], [3, [0]]]}
    assert act(bridge, move)["status"] == "committed"
    delayed = bridge.call("view")
    assert delayed["details"][2]["stops"][0][1] == 50
    assert bridge.call("verify", version="parallel", routes=delayed["routes"], score=delayed["score"])["deliverable"]
    assert act(bridge, {"kind": "remove", "tasks": [0]})["status"] == "committed"
    removed = bridge.call("view")
    assert removed["details"][2]["stops"][0][1] == 10
    bridge.call("verify", version="parallel", routes=removed["routes"], score=removed["score"])
    bridge.call("restore", state=premove)
    assert bridge.call("view") == route
    bridge.call("restore", state=snapshot)
    assert bridge.call("view")["unassigned"] == 5
    bridge.call("close")


def crossing_groups(bridge, cfg):
    req = toy(4)
    req["problem"]["precedences"] = [{"first": i, "second": i + 1} for i in range(3)]
    req["problem"]["relatedPairs"] = [{"first": 0, "second": 2}, {"first": 1, "second": 3}]
    bridge.call("load_frozen", request=req, version="crossing")
    bridge.call("joint_begin", seed=271)
    deadline = monotonic_ns() + 2_000_000_000
    root = bridge.call("snapshot")
    initial = menu(bridge, deadline)
    assert any(c["kind"] == "ready" for c in initial["candidates"])
    choice = initial["candidates"][0]
    assert execute(bridge, choice, deadline)["status"] == "committed"
    assert execute(bridge, choice, deadline)["status"] == "stale"
    bridge.call("restore", state=root)
    assert execute(bridge, choice, deadline)["status"] == "stale"
    start = monotonic_ns()
    last, _, _ = construct(bridge, cfg["measurement"], deadline, start)
    assert last["deliverable"]
    working = bridge.call("view")
    terminal = bridge.call("native", version="crossing", seed=271, us=0, start="working")
    assert terminal["deliverable"] and terminal["routes"] == working["routes"] == terminal["handoff"]["routes"]
    assert terminal["score"] == working["score"] == terminal["handoff"]["score"]
    bridge.call("close")
    bridge.call("load_frozen", request=req, version="crossing")
    bridge.call("joint_begin", seed=271)
    fresh = menu(bridge, deadline)["candidates"][0]
    assert fresh["id"] == choice["id"] and fresh["revision"] == choice["revision"]
    assert execute(bridge, choice, deadline)["reason"] == "stale_request"
    bridge.call("close")


def execution_facts(bridge):
    req = toy(4)
    p = req["problem"]
    p["tickets"][0].update(pinned=True, originalAgent=0)
    p["tickets"][3].update(type="TICKET_TYPE_DELIVERY", demand=["1", "7"])
    p["execution"] = {"routes": [{"agent": 0, "initialLoad": {"values": ["1", "6"]},
                                   "lockedPrefix": [0], "completedTickets": 1}],
                      "pastDependencies": [{"ticket": 2, "agent": 0, "finishedAt": "40", "afterFinish": True}]}
    req["initialSolution"] = {"routes": [{"agent": 0, "tickets": [0]}]}
    bridge.call("load_frozen", request=req, version="execution")
    assert act(bridge, {"kind": "transaction", "routes": [[0, []], [1, [0]]]})["reason"] == "ineligible_or_protected_ticket"
    tx = {"kind": "transaction", "routes": [[0, [0, 3]], [1, [2]]]}
    assert act(bridge, tx)["status"] == "committed"
    view = bridge.call("view")
    assert view["details"][1]["stops"][0][1] == 40 and view["details"][0]["peak"] == [1, 6]
    assert not bridge.call("verify", version="execution", routes=view["routes"], score=view["score"])["physical_ok"]
    bridge.call("close")


def mapping(bridge, run):
    group = read(run / "split.json")["groups"]["train"][0]
    scene = read(run / group["file"])
    original = read(run / "certificates" / f"{group['key']}.json.gz")["witnesses"][0]
    changed, order = permute_frozen(scene, random.Random(456))
    ticket = inverse(order["tickets"])
    routes = [[ticket[t] for t in original["routes"][agent]] for agent in order["agents"]]
    info = bridge.call("load_frozen", request=changed["frozen_request"], version=changed["version"])
    assert sorted(info["precedences"]) == sorted([ticket[edge.get("first", 0)], ticket[edge.get("second", 0)]]
                                                for edge in scene["frozen_request"]["problem"]["precedences"])
    audit = bridge.call("verify", version=changed["version"], routes=routes, score=original["score"])
    assert audit["deliverable"]
    bridge.call("close")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(ROOT / "configs/dependency-first-feasible.json")
    validate(args.run / "legacy-verify", read(ROOT / "configs/debug.json"))
    with Bridge() as bridge:
        retry(bridge)
        atomic(bridge)
        crossing_groups(bridge, cfg)
        execution_facts(bridge)
        mapping(bridge, args.run)
    record = {key: "pass" for key in ("retry", "partial_slots", "atomic", "cross_group_dag", "stale_versions",
                                       "exact_handoff", "execution_facts", "reordered_witness_oracle")}
    write(args.run / "dependency-verification.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
