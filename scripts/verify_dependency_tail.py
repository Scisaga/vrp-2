"""Executable checks for transactional cold-chain completion."""

from random import Random

from vrp2.bridge import Bridge, BridgeError
from vrp2.dependency_scenes import permute_frozen
from vrp2.dependency_verify import toy
from vrp2.scenes import inverse


def instance(*, late=False, execution=False):
    request = toy(6, agents=3)
    p = request["problem"]
    for a, skills, load in zip(p["agents"], ("cold", "cold", "prep"), (2, 4, 0)):
        a.update(skills=[skills], capacity=[str(load)] * 2)
    for i, job in enumerate(p["tickets"]):
        job["skillsRequired"] = ["prep" if i in (0, 3) else "cold"]
    p["tickets"][2].update(type="TICKET_TYPE_DELIVERY", demand=["4", "4"])
    p["tickets"][5].update(type="TICKET_TYPE_DELIVERY", demand=["2", "2"])
    p["precedences"] = [{"first": i, "second": i + 1} for i in (0, 1, 3, 4)]
    p["relatedPairs"] = [{"first": i, "second": i + 1} for i in (1, 4)]
    p["weights"].update({key: {"hard": "1"} for key in (
        "agentSkillsAccordWithTicketSkills", "serviceFinishedAfterMaxEndTime",
        "ticketStartServiceTimeMatchExpected", "agentShiftOvertime",
    )})
    if late:
        p["tickets"][3]["duration"] = "50"
        p["tickets"][2].update(latestStart="30", latestEnd="40")
    if execution:
        p["execution"] = {}
    request["initialSolution"] = {"routes": [
        {"agent": 0, "tickets": [1]}, {"agent": 1, "tickets": [4, 5]}, {"agent": 2, "tickets": [3, 0]},
    ]}
    return request


def load(bridge, version, **fields):
    bridge.call("load_frozen", version=version, request=instance(**fields))
    bridge.call("joint_begin", seed=271)


def repair(bridge, version, **fields):
    return bridge.call("repair_tail", version=version, seed=271, **fields)


def main():
    with Bridge() as bridge:
        version = "ejection"
        load(bridge, version)
        before = bridge.call("view")
        snapshot = bridge.call("snapshot")
        old = bridge.call("joint_menu", repair=True)["candidates"][0]
        assert repair(bridge, version, us=0)["stop"] == "deadline"
        assert bridge.call("view") == before
        try:
            repair(bridge, "outdated")
        except BridgeError as err:
            assert "version" in str(err)
        else:
            raise AssertionError("repair accepted another version")
        moved = repair(bridge, version, us=1_000_000)
        assert moved["deliverable"] and moved["unassigned"] == 0
        assert moved["stats"]["commits"][0]["ejected"] == [4]
        stale = bridge.call("joint_execute", revision=old["revision"], request_id=old["request_id"],
                            candidate=old["id"])
        assert stale["status"] == "stale"
        verified = bridge.call("finish", version=version)
        assert verified["deliverable"] and verified["routes"] == [[4, 5], [1, 2], [3, 0]]
        assert verified["score"] == moved["after"]
        bridge.call("restore", state=snapshot)
        assert bridge.call("view") == before
        bridge.call("close")

        version = "retime"
        load(bridge, version, late=True)
        assert repair(bridge, version, us=1_000_000)["unassigned"] == 1
        result = repair(bridge, version, rebuild=True, us=1_000_000)
        assert result["deliverable"] and any(move["operator"] == "rebuild" for move in result["stats"]["commits"])
        verified = bridge.call("finish", version=version)
        assert verified["deliverable"] and verified["routes"] == [[4, 5], [1, 2], [0, 3]]
        bridge.call("close")

        scene, order = permute_frozen({"version": "permute", "frozen_request": instance(late=True)}, Random(45))
        version = scene["version"]
        bridge.call("load_frozen", version=version, request=scene["frozen_request"])
        bridge.call("joint_begin", seed=271)
        assert repair(bridge, version, rebuild=True, us=1_000_000)["deliverable"]
        tickets = inverse(order["tickets"])
        expected = [[tickets[t] for t in [[4, 5], [1, 2], [0, 3]][a]] for a in order["agents"]]
        assert bridge.call("finish", version=version)["routes"] == expected
        bridge.call("close")

        version = "execution"
        load(bridge, version, execution=True)
        snapshot = bridge.call("view")
        assert repair(bridge, version, rebuild=True, us=1_000_000)["status"] == "unchanged"
        assert bridge.call("view") == snapshot
        bridge.call("close")
    print("pass: ejection, upstream retiming, independent verification, deadline, version, rollback, permutation and execution guard")


if __name__ == "__main__":
    main()
