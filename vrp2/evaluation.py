"""固定验证配置、同总时限对照与模型依赖诊断。"""

import os
import platform
import random
import subprocess
from pathlib import Path
from time import monotonic_ns, process_time_ns

import torch
import transformers

from .bridge import Bridge
from .episode import Episode, MODES, signature
from .io import MODEL, MODEL_SHA256, REVISION, digest, provenance, read, write
from .scenes import engine_payload, order, permute
from .training import load_model, sha_file

METHODS = (*MODES, "native")


def memory(pid):
    path = Path(f"/proc/{pid}/status")
    if path.exists():
        stats = (line.split() for line in path.read_text().splitlines() if line.startswith(("VmRSS:", "VmHWM:")))
        return {name.rstrip(":"): int(amount) * 1024 for name, amount, _ in stats}
    return {}


def request(bridge, cfg, load_scene, method, seed, budget_s, model=None):
    learned = method in ("B", "C", "D")
    if learned and model.gpu:
        torch.cuda.reset_peak_memory_stats()
    bridge.reset_timing()
    worker_start = bridge.cpu_ns
    py_start = process_time_ns()
    started = monotonic_ns()
    deadline = started + round(budget_s * 1e9)
    scene = load_scene()
    load_ns = monotonic_ns() - started
    if method == "native":
        bridge.call("load", scene=engine_payload(scene))
        handoff = monotonic_ns()
        remaining_us = max(0, (deadline - handoff) // 1000 - cfg["measurement"]["reserve_ms"] * 1000)
        terminal = bridge.call("native", seed=seed, version=scene["version"], us=remaining_us)
        history = terminal.pop("history")
        for row in history:
            row["ns"] = handoff - started + row.pop("search_us") * 1000
        result = {"terminal": terminal, "initial": None, "partial_initial": None, "first_ns": next(
            (h["ns"] for h in history if h["deliverable"]), None), "history": history, "rounds": None,
            "termination": terminal["native"]["stop_reason"], "metrics": {}}
        trace, contexts = None, None
    else:
        episode = Episode(bridge, scene, cfg, seed, method, model, started=started, deadline=deadline,
                          rounds=cfg["measurement"]["max_rounds"])
        result = episode.run()
        trace, contexts = episode.trace, episode.context_refs
    bridge.call("close")
    elapsed_ns = monotonic_ns() - started
    py_ns = process_time_ns() - py_start
    rust_ns = None if worker_start is None or bridge.cpu_ns is None else bridge.cpu_ns - worker_start
    peak = torch.cuda.max_memory_allocated() if learned and model.gpu else 0
    metrics = result["metrics"]
    gpu_ns = sum(v for k, v in metrics.items() if k.endswith("_gpu_ns"))
    record = {"group": scene["group"], "version": scene["version"], "family": scene["parameters"]["family"],
              "method": method, "seed": seed, "budget_s": budget_s, "elapsed_ns": elapsed_ns, "file_projection_ns": load_ns,
              "over_ns": max(0, elapsed_ns - (deadline - started)), "python_cpu_ns": py_ns, "worker_cpu_ns": rust_ns,
              "gpu_stream_ns": gpu_ns, "gpu_peak_allocated_bytes": peak, "process_memory": {
                  "supervisor": memory(os.getpid()), "worker": memory(bridge.process.pid)},
              "timing": dict(bridge.timing), **result}
    record["deliverable_on_time"] = result["terminal"]["deliverable"] and not record["over_ns"]
    return record, {"actions": trace, "contexts": contexts}


def hardware(model):
    data = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "cpu_count": os.cpu_count(), "device": str(model.device),
            "rust": subprocess.run(["rustc", "--version"], capture_output=True, text=True).stdout.strip()}
    if model.gpu:
        gpu = torch.cuda.get_device_properties(model.device)
        data.update({"gpu": gpu.name, "gpu_total_bytes": gpu.total_memory})
    data["pip_freeze"] = subprocess.run([os.sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout.splitlines()
    return data


def load_selected(run, cfg, model_dir, device):
    selected = read(run / "selected.json")
    if selected["config_hash"] != digest(cfg):
        raise ValueError("selection config changed after checkpoint evaluation")
    checkpoint = run / selected["checkpoint"]
    if sha_file(checkpoint) != selected["sha256"]:
        raise ValueError("selected checkpoint changed")
    source = provenance()
    started = monotonic_ns()
    model = load_model(model_dir, cfg, device, checkpoint, source)
    if model.gpu:
        torch.cuda.synchronize()
    return model, selected, monotonic_ns() - started, source


def calibrate(run, cfg, bridge, model, selected, load_ns):
    path = run / "validation" / "timing.json"
    if path.exists():
        record = read(path)
        if record["checkpoint"] != selected["sha256"]:
            raise ValueError("timing pilot checkpoint differs from selection")
        return record
    groups = read(run / "split.json")["groups"]["validation"][:4]
    seed = cfg["measurement"]["seeds"][0]
    budgets = cfg["measurement"]["budgets_s"]
    cold, _ = request(bridge, cfg, lambda: read(run / groups[0]["file"]), "D", seed, max(budgets), model)
    rows = []
    for group in groups:
        for budget in budgets:
            for method in ("A", "D"):
                result, _ = request(bridge, cfg, lambda: read(run / group["file"]), method, seed, budget, model)
                rows.append(result)
    record = {"checkpoint": selected["sha256"], "model_load_ns": load_ns, "cold_first_request": cold,
              "resident_rows": rows, "timing": cfg["measurement"], "scope": "validation_only"}
    write(path, record)
    print(f"timing validation: {[sum(row['initial'] is not None and row['rounds'] > 0 for row in rows if row['budget_s'] == b and row['method'] == 'D') for b in budgets]} / {len(groups)} D construction and repair", flush=True)
    return record


def evaluate(run, cfg, model_dir, device, split="test"):
    model, selected, load_ns, source = load_selected(run, cfg, model_dir, device)
    out = run / "evaluation" / split
    split_meta = read(run / "split.json")
    manifest = {"selected": selected["sha256"], "checkpoint": selected["checkpoint"], "config": cfg["measurement"],
                "model": MODEL, "revision": REVISION, "base_sha256": MODEL_SHA256, "source": source,
                "dataset_hash": digest(split_meta), "methods": list(METHODS), "scope": "frozen_snapshot", "split": split,
                "mechanism_operators": ["enumerated_strict_insert", "specified_remove", "repair", "restart_from_best"],
                "native_operators": "vrp-1 default Candidate, 1 thread", "hardware": hardware(model)}
    with Bridge() as bridge:
        timing = calibrate(run, cfg, bridge, model, selected, load_ns)
        budgets, seeds = (timing["timing"][k] for k in ("budgets_s", "seeds"))
        protocol = out / "frozen.json"
        if protocol.exists() and read(protocol) != manifest:
            raise ValueError("source, environment or frozen evaluation configuration changed")
        write(protocol, manifest)
        for i, group in enumerate(split_meta["groups"][split], 1):
            for seed in seeds:
                for end in budgets:
                    shuffled = list(METHODS)
                    random.Random(group["seed"] + seed + round(end * 1000)).shuffle(shuffled)
                    for method in shuffled:
                        key = f"{group['key']}-{seed}-{end:g}-{method}"
                        destination = out / "rows" / f"{key}.json.gz"
                        if destination.exists():
                            continue
                        record, trace = request(bridge, cfg, lambda: read(run / group["file"]), method, seed, end, model)
                        write(destination, {"row": record, "trace": trace})
            print(f"evaluate {split}: {i}/{len(split_meta['groups'][split])} complete", flush=True)
    return out


def fixed(bridge, scene, cfg, model, seed, ablation):
    episode = Episode(bridge, scene, cfg, seed, "D", model, ablation=ablation)
    outcome = episode.run()
    record = {"scene": scene["version"], "seed": seed, "result": outcome, "signature": signature(episode.trace),
              "trace": episode.trace, "contexts": episode.context_refs}
    bridge.call("close")
    return record


def replay(run, cfg, model_dir, device, group=None, seed=None):
    model, selected, _, _ = load_selected(run, cfg, model_dir, device)
    manifest = read(run / "split.json")["groups"]
    rows = [row for entries in manifest.values() for row in entries if row["key"] == group] if group else manifest["validation"][:1]
    if not rows:
        raise ValueError(f"unknown group: {group}")
    scene = read(run / rows[0]["file"])
    seed = cfg["measurement"]["seeds"][0] if seed is None else seed
    with Bridge() as bridge:
        result = fixed(bridge, scene, cfg, model, seed, "normal")
    del model
    other, _, _, _ = load_selected(run, cfg, model_dir, device)
    with Bridge() as bridge:
        again = fixed(bridge, scene, cfg, other, seed, "normal")
    if result["signature"] != again["signature"] or result["result"]["terminal"] != again["result"]["terminal"]:
        raise RuntimeError("fixed-budget reload replay diverged")
    saved = read(run / "validation" / f"{selected['stage']}.json")["rows"]
    for row in saved:
        if row["group"] == rows[0]["key"] and seed == cfg["measurement"]["seeds"][0]:
            assert row["score"] == result["result"]["terminal"]["score"]
            if "signature" in row:
                assert row["signature"] == result["signature"]
    path = run / "replay" / f"{rows[0]['key']}-{seed}.json.gz"
    write(path, {"checkpoint_sha256": selected["sha256"], "match": True, **result})
    print(f"reload replay: {path}, {result['result']['terminal']['score']} and {len(result['trace'])} actions", flush=True)
    return result


def action_ids(trail, scene):
    output = []
    for row in trail:
        action = row["action"]
        if action is None:
            continue
        if action["kind"] == "remove":
            output.append(("remove", sorted(scene["tickets"][t]["id"] for t in action["tasks"])))
        else:
            output.append(("insert", scene["tickets"][action["task"]]["id"], scene["agents"][action["agent"]]["id"], action["at"]))
    return output


def diagnose(run, cfg, model_dir, device):
    model, selected, _, _ = load_selected(run, cfg, model_dir, device)
    data = read(run / "split.json")["groups"]["test"][:8]
    rows = []
    with Bridge() as bridge:
        for group in data:
            scene = read(run / group["file"])
            seed = cfg["measurement"]["seeds"][0]
            reordered = permute(scene, order(scene, random.Random(seed + group["seed"])))
            baseline = fixed(bridge, scene, cfg, model, seed, "normal")
            zero = fixed(bridge, scene, cfg, model, seed, "zero")
            rear = fixed(bridge, reordered, cfg, model, seed, "normal")
            originals = action_ids(baseline["trace"], scene)
            rows.append({"group": group["key"], "normal": baseline["result"]["terminal"],
                         "zero": zero["result"]["terminal"], "reordered": rear["result"]["terminal"],
                         "zero_same_trajectory": originals == action_ids(zero["trace"], scene),
                         "reorder_same_first": originals[:1] == action_ids(rear["trace"], reordered)[:1],
                         "reorder_same_trajectory": originals == action_ids(rear["trace"], reordered)})
    write(run / "evaluation" / "diagnosis.json", {"rows": rows, "checkpoint": selected["sha256"],
                                                   "scope": "fixed_engine_ticks"})
    return rows
