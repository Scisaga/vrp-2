"""A half-assigned batch can require both three delivery routes and one preparation edit."""

from time import monotonic_ns

from scripts.verify_dependency_tail_qwen import instance
from vrp2 import tail_decision as td
from vrp2.bridge import Bridge


def fixture(*, mandatory_first=False, outside=False):
    req = instance()
    problem = req["problem"]
    problem["agents"][3]["startTime"] = "0"
    problem["tickets"][3].update(latestStart="35", latestEnd="45")
    problem["tickets"][8]["duration"] = "50"
    if mandatory_first:
        problem["tickets"][8]["latestStart"] = "0"
    problem["weights"].update({key: {"hard": "1"} for key in (
        "ticketStartServiceTimeMatchExpected", "serviceFinishedAfterMaxEndTime", "agentShiftOvertime"
    )})
    problem["precedences"][-1] = {"first": 8, "second": 4}
    req["initialSolution"]["routes"][-1]["tickets"] = [8, 0]
    if outside:
        problem["agents"].append({**problem["agents"][0], "id": "A4", "skills": ["outside"]})
        problem["tickets"].append({"id": "T9", "duration": "10", "latestStart": "55",
                                   "latestEnd": "65", "skillsRequired": ["outside"]})
        problem["precedences"].append({"first": 8, "second": 9})
        req["initialSolution"]["routes"].append({"agent": 4, "tickets": [9]})
    return req


def open_menu(bridge, version, **fields):
    bridge.call("load_frozen", request=fixture(**fields), version=version)
    bridge.call("joint_begin", seed=271)
    options = td.menu_for(bridge, version, monotonic_ns() + 1_000_000_000, {"menu": 192})
    assert options["coverage"]["partial"] == options["coverage"]["partial_entered"] == 1
    candidate, = options["candidates"]
    assert len(candidate["moves"]) == 3 and candidate["mode"] == "home_exchange"
    return options


def attempt(bridge, version, options, *, retime=False, work=16):
    return td.execute(bridge, version, options, [0], monotonic_ns() + 1_000_000_000,
                      work, reorder_preparation=retime)


def main():
    with Bridge() as bridge:
        version = "retime-three"
        options = open_menu(bridge, version)
        baseline = bridge.call("snapshot")
        assert attempt(bridge, version, options)["trials"][0]["status"] == "route_timing"
        assert attempt(bridge, version, options, retime=True, work=4)["stop"] == "evaluation_limit"
        assert td.state_hash(bridge.call("snapshot")) == td.state_hash(baseline)
        result = attempt(bridge, version, options, retime=True)
        assert result["deliverable"] and result["route_trials"] == 5 and result["full_trials"] == 1
        evidence = result["trials"][0]["preparation"]
        assert evidence["fixed_status"] == "route_timing" and evidence["agents"] == [3]
        assert evidence["advanced"] == [{"ticket": 0, "before": 60, "required": 25, "after": 10}]
        finish = bridge.call("finish", version=version)
        assert finish["oracle_ok"] and finish["deliverable"] and finish["score"][0] == 0
        assert [set(route) for route in finish["routes"]] == [{1, 2, 3}, {4, 5}, {6, 7}, {0, 8}]
        assert finish["routes"][3] == [0, 8]
        stale = bridge.call("tail_execute", version=version, **td.stamp(options), order=[0], reorder_preparation=True)
        assert stale["status"] == "stale"
        bridge.call("close")

        for boundary in ("mandatory_first", "outside"):
            options = open_menu(bridge, boundary, **{boundary: True})
            baseline = bridge.call("snapshot")
            failed = attempt(bridge, boundary, options, retime=True)
            assert failed["trials"][0]["preparation"]["status"] == "preparation_timing"
            assert td.state_hash(bridge.call("snapshot")) == td.state_hash(baseline)
            bridge.call("close")
    print("pass: atomic three-car and preparation repair, outside successor, budget, rollback and exact oracle")


if __name__ == "__main__":
    main()
