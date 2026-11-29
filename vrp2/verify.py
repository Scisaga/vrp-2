"""核对评分、执行保护、动作映射与会话恢复。"""

import copy
import random
from base64 import b64encode

from .bridge import Bridge, BridgeError
from .episode import Episode, counts_for, signature
from .io import write
from .scenes import engine_payload, inverse, make_scene, order, permute


def act(bridge, action, commit=True, improve=False, limit=None):
    return bridge.call("act", action=action, commit=commit, improve=improve, limit=limit, us=None)


def trial_positions(bridge, t):
    return bridge.call("slots", task=t, limit=None, us=None)["slots"]


def protected(bridge, cfg):
    scene = make_scene("verify-protected", 24, "protected", cfg["seed"])
    info = bridge.call("load", scene=engine_payload(scene))
    anchor = next(r for r in scene["execution"]["routes"] if r["prefix"])
    a, t = anchor["agent"], anchor["prefix"][0]
    fixed = next(i for i, job in enumerate(scene["tickets"]) if job["pinned"] and i != t)
    assert act(bridge, {"kind": "remove", "tasks": [t]})["reason"] == "protected_ticket"
    assert act(bridge, {"kind": "remove", "tasks": [fixed]})["reason"] == "protected_ticket"
    assert act(bridge, {"kind": "relocate", "task": t, "agent": a, "at": 1})["reason"] == "locked_prefix_or_execution"
    assert act(bridge, {"kind": "remove", "tasks": [900]})["reason"] == "unknown_ticket"
    other = next(v for v in scene["initial"][a] if v not in (t, fixed))
    assert act(bridge, {"kind": "remove", "tasks": [other, other]})["reason"] == "duplicate_ticket"
    candidate = next(i for i, agents in enumerate(info["candidates"]) if a in agents and i not in scene["initial"][a])
    assert act(bridge, {"kind": "insert", "task": candidate, "agent": a, "at": 0})["reason"] == "locked_prefix_or_execution"
    assert act(bridge, {"kind": "insert", "task": candidate, "agent": a, "at": 999})["reason"] == "unknown_position"
    assert act(bridge, {"kind": "remove", "tasks": [other]}, limit=0)["status"] == "budget_exhausted"
    try:
        bridge.call("finish", version="stale")
    except BridgeError as error:
        assert "version differs" in str(error)
    else:
        raise AssertionError("outdated execution version accepted")
    assert bridge.call("view")["routes"] == scene["initial"]
    removed = act(bridge, {"kind": "remove", "tasks": [other]})
    assert removed["status"] == "committed"
    routes = bridge.call("view")["routes"]
    bridge.call("verify", version=scene["version"], routes=routes, score=removed["after"])
    insert = act(bridge, {"kind": "insert", "task": other, "agent": a, "at": len(routes[a])}, improve=True)
    assert insert["status"] == "committed" and bridge.call("view")["routes"] == scene["initial"]
    bridge.call("verify", version=scene["version"], routes=scene["initial"], score=insert["after"])
    bridge.call("close")


def equal_and_cross(bridge):
    scene = {"version": "equal-cross", "agents": [{"id": f"r{i}", "start": 0, "end": 0, "shift": [0, 1000],
                                                   "capacity": 10, "skills": [], "matrix": 0} for i in range(2)],
             "tickets": [{"id": f"t{i}", "location": 0, "duration": 0, "window": [0, 1000],
                          "demand": 1, "skills": []} for i in range(3)],
             "matrices": [{"n": 1, "duration": [0], "distance": [0]}], "weights": {},
             "initial": [[0, 1], [2]]}
    bridge.call("load", scene=scene)
    action = {"kind": "relocate", "task": 0, "agent": 0, "at": 1}
    result = act(bridge, action)
    assert result["status"] == "committed" and result["before"] == result["after"]
    assert bridge.call("view")["routes"] == [[1, 0], [2]]
    assert act(bridge, action)["status"] == "no_change"
    cross = {"kind": "relocate", "task": 0, "agent": 1, "at": 0}
    trial = act(bridge, cross, commit=False)
    assert trial["status"] == "trial" and trial["affected"] == [0, 1] and trial["after"] == trial["before"]
    moved = [[1], [0, 2]]
    bridge.call("verify", version=scene["version"], routes=moved, score=trial["proposed"])
    assert act(bridge, cross, improve=True)["status"] == "rejected"
    assert act(bridge, cross)["after"] == trial["proposed"]
    assert bridge.call("view")["routes"] == moved
    bridge.call("close")


def mapping_and_restore(bridge, cfg):
    scene = make_scene("verify-mapping", 32, "mixed", cfg["seed"] + 37)
    mapping = order(scene, random.Random(cfg["seed"]))
    other = permute(scene, mapping)
    bridge.call("load", scene=engine_payload(scene))
    base_score = bridge.call("verify", version=scene["version"], routes=scene["witness"])["score"]
    old_slots = [trial_positions(bridge, t) for t in range(len(scene["tickets"]))]
    bridge.call("close")
    bridge.call("load", scene=engine_payload(other))
    assert bridge.call("verify", version=other["version"], routes=other["witness"])["score"] == base_score
    for old_t, slots in enumerate(old_slots):
        new_t = inverse(mapping["tickets"])[old_t]
        changed = [[mapping["agents"][a], at, score, delta] for a, at, score, delta in trial_positions(bridge, new_t)]
        assert sorted(changed) == sorted(slots)
    bridge.call("close")

    search = Episode(bridge, other, cfg, 60489, rounds=3)
    for _ in range(12):
        assert search.ready()
        search.step()
    snapshot = search.snapshot()
    assert snapshot["phase"] == "construct"
    start = len(search.trace)
    expected = search.run()["terminal"]
    sig = signature(search.trace[start:])
    search.restore(snapshot)
    search.trace = []
    assert search.run()["terminal"] == expected and signature(search.trace) == sig
    bridge.call("close")
    return base_score, sig


def model_padding(run, cfg, model_dir, device):
    import torch

    from .training import init_model

    model = init_model(model_dir, cfg, device)
    frames = []
    with Bridge() as bridge:
        for i, count in enumerate((24, 32)):
            scene = make_scene(f"verify-padding-{i}", count, "mixed", 7811 + i)
            ep = Episode(bridge, scene, cfg, 456)
            frames.append((model.prepare(scene, ep.static), ep.context))
            bridge.call("close")
    with torch.inference_mode():
        single = model.contexts(frames[:1])[0].float()
        padded, longer = model.contexts(frames)
    delta = float((single - padded.float()).abs().max())
    relative_rms = float((single - padded.float()).square().mean().sqrt() / single.square().mean().sqrt())
    assert single.shape == padded.shape and longer.shape[0] > single.shape[0]
    assert relative_rms < .06, (delta, relative_rms)
    return {"max_abs": delta, "relative_rms": relative_rms, "lengths": [len(single), len(longer)]}


def native_handoff(bridge, cfg):
    scene = make_scene("verify-native-warmstart", 24, "protected", 3918)
    ep = Episode(bridge, scene, cfg, 502, rounds=0)
    constructed = ep.run()["terminal"]
    fields = {"version": scene["version"], "seed": 502, "us": 0}
    default = bridge.call("native", **fields)
    warm = bridge.call("native", **fields, from_incumbent=True)
    assert default["routes"] == scene["initial"] and default["routes"] != warm["routes"]
    assert warm["routes"] == constructed["routes"] and warm["score"] == constructed["score"]
    assert warm["oracle_ok"] and warm["native"]["evaluated"] == 0
    bridge.call("close")


def frozen_request(bridge):
    roads = b64encode(bytes(16)).decode()
    problem = {"locations": [{"id": "L0000"}, {"id": "L0001"}], "matrices": [{"durations": roads, "distances": roads}],
               "capacityDimensions": [{"name": "C0000"}, {"name": "C0001"}],
               "agents": [{"id": "A0000", "capacity": ["2", "2"]}, {"id": "A0001", "capacity": ["2", "2"]}],
               "tickets": [{"id": "T0000", "duration": "10", "latestStart": "300", "latestEnd": "300"},
                           {"id": "T0001", "type": "TICKET_TYPE_DELIVERY", "location": 1, "demand": ["0", "3"],
                            "latestStart": "300", "latestEnd": "300"}],
               "precedences": [{"first": 0, "second": 1}]}
    routes = [{"agent": 0, "tickets": [0]}, {"agent": 1, "tickets": [1]}]
    bridge.call("load_frozen", version="verify-canonical", request={"problem": problem, "initialSolution": {"routes": routes}})
    view = bridge.call("view")
    child = view["details"][1]
    assert child["peak"] == [0, 3] and child["stops"][0][1] == 10
    audit = bridge.call("finish", version="verify-canonical")
    assert audit["constraints"]["agent_capacity"] == 1 and not audit["physical_ok"]
    bridge.call("close")


def validate(run, cfg, model_dir=None, device="cuda"):
    with Bridge() as bridge:
        protected(bridge, cfg)
        equal_and_cross(bridge)
        score, behavior = mapping_and_restore(bridge, cfg)
        native_handoff(bridge, cfg)
        frozen_request(bridge)
        assert bridge.call("rank", scores=[[0, -1, -1], [0, -2, 0], [0, -1, -1], [-1, 0, 0]]) == [0, 1, 0, 2]
    assert counts_for(0, [2, 4, 8]) == [] and counts_for(3, [2, 4, 8]) == [2, 3]
    result = {"engine": "pass", "ordered_score": score, "restored_signature": behavior,
              "protected_prefix": "pass", "equal_score_changed_route": "pass", "multi_matrix_mapping": "pass",
              "budget_limit": "pass", "oracle_parity": "pass", "empty_and_small_removal_masks": "pass",
              "native_handoff": "pass", "canonical_frozen_request": "pass"}
    if model_dir is not None:
        result["padding"] = model_padding(run, cfg, model_dir, device)
    write(run / "verification.json", result)
    print(result, flush=True)
    return result
