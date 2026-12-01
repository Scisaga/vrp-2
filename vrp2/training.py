"""分支监督、模型自产数据聚合、可恢复训练和留出前的验证选择。"""

import hashlib
import random
from collections import defaultdict
from time import monotonic_ns

import numpy as np
import torch
from torch.nn import functional as F

from .bridge import Bridge
from .episode import Episode, signature
from .features import LEG_TIME, LENGTH, LOAD, SCORE, TIME
from .io import MODEL, MODEL_SHA256, REVISION, SCHEMA, digest, provenance, read, write
from .model import Frame, Policy
from .sampling import FOLLOWUP, collect
from .scenes import permute

PHASES = ("construct", "repair", "remove")
MODULES = ("relations", "input_adapter", "output_adapter", "dynamic_heads", "insert", "remove", "preference", "lora")


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def kind(name):
    if name.startswith("qwen."):
        return "lora"
    if name.startswith("fresh_"):
        return "dynamic_heads"
    if name.startswith(("insert_", "slot_logit")):
        return "insert"
    if name.startswith("remove_"):
        return "remove"
    if name.startswith("removed_repr"):
        return "preference"
    return name.split(".")[0]


def compatibility(cfg, source):
    return {"schema": SCHEMA, "engine_revision": source["engine_revision"], "engine_hash": source["engine_hash"],
            "model": MODEL, "revision": REVISION, "base_sha256": MODEL_SHA256,
            "policy": cfg["policy"], "normalization": {"time": TIME, "leg_time": LEG_TIME, "length": LENGTH,
                                                         "load": LOAD, "score": SCORE.tolist()}}


def init_model(model_dir, cfg, device):
    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    return Policy(model_dir, cfg["policy"], device)


def inspect_checkpoint(path, cfg, source):
    result = torch.load(path, map_location="cpu", weights_only=True)
    if result["compatibility"] != compatibility(cfg, source):
        raise ValueError("checkpoint environment, action format or model mismatch")
    return result


def load_model(model_dir, cfg, device, path, source):
    info = inspect_checkpoint(path, cfg, source)
    if not info["complete"]:
        raise ValueError("evaluation requires a complete checkpoint")
    model = init_model(model_dir, cfg, device)
    if info["targets"] != model.targets:
        raise ValueError("checkpoint adapter target list mismatch")
    model.load_extra(info["parameters"])
    model.eval()
    return model


class Corpus:
    def __init__(self, run, editions, policy):
        self.groups = {name: defaultdict(list) for name in editions}
        for edition in editions:
            for path in sorted((run / "labels" / edition).glob("*.json.gz")):
                label = read(path)
                scene = permute(read(run / label["source_file"]), label["permutation"])
                case = policy.prepare(scene, label["static"])
                for sample in label["groups"]:
                    if sample["rollout"]["policy"] != FOLLOWUP:
                        raise ValueError("unexpected continuation policy")
                    self.groups[edition][sample["root"]["phase"]].append((case, sample))
            if any(not self.groups[edition][phase] for phase in PHASES):
                raise RuntimeError(f"insufficient labels for one of {PHASES} in {edition}")

    def batch(self, rng, size, update, previous_fraction):
        editions = list(self.groups)
        entries = []
        for offset in range(size):
            phase = PHASES[(update * size + offset) % len(PHASES)]
            edition = editions[-1] if len(editions) == 1 or rng.random() >= previous_fraction else rng.choice(editions[:-1])
            entries.append((edition, *rng.choice(self.groups[edition][phase])))
        return entries


def insert_losses(frame, alternatives, winners, menus):
    valid = menus["available"]
    task_probs = frame.task_logits(valid).log_softmax(0)
    prepared, values, log_probs = {}, [], []
    for i, choice in enumerate(alternatives):
        t, a, at = (choice["action"][k] for k in ("task", "agent", "at"))
        slots = menus["slots"][str(t)]
        if t not in prepared:
            prepared[t] = frame.insertion(t, slots)
        agents, by_agent, agent_logits, position, embeddings = prepared[t]
        indices = by_agent[a]
        idx = next(j for j, raw in enumerate(indices) if slots[raw][1] == at)
        values.append(frame.policy.preference(embeddings[indices[idx]]).squeeze())
        if i in winners:
            log_probs.append(task_probs[valid.index(t)] + agent_logits.log_softmax(0)[agents.index(a)]
                             + position[indices].log_softmax(0)[idx])
    return {"insertion": -torch.logsumexp(torch.stack(log_probs), 0)}, torch.stack(values)


def removal_losses(frame, alternatives, winners, menus):
    counts, move = menus["counts"], menus["movable"]
    sizes, items = frame.removal(move, counts)
    sets = [row["action"]["tasks"] for row in alternatives]
    good_sizes = sorted({counts.index(len(sets[i])) for i in winners})
    count = -torch.logsumexp(sizes.log_softmax(0)[good_sizes], 0)
    good = [sets[i] for i in winners]
    # 对等优的集合等权，避免赋予集合内任意顺序监督含义。
    labels = items.new_tensor([sum(t in tasks for tasks in good) / len(good) for t in move])
    positive = -(F.logsigmoid(items) * labels).sum() / labels.sum()
    negative = -(F.logsigmoid(-items) * (1 - labels)).sum() / (1 - labels).sum().clamp_min(1)
    inputs = [torch.cat((frame.t[ts].mean(0), frame.g, frame.g.new_tensor([len(ts) / 8]))) for ts in sets]
    values = frame.policy.preference(frame.policy.removed_repr(torch.stack(inputs))).flatten()
    return {"remove_count": count, "remove_set": (positive + negative) / 2}, values


def loss_for(frame, sample):
    alternatives, ranks, menus = (sample[k] for k in ("alternatives", "ranks", "menus"))
    winners = {i for i, rank in enumerate(ranks) if rank == 0}
    calc = removal_losses if sample["root"]["phase"] == "remove" else insert_losses
    losses, values = calc(frame, alternatives, winners, menus)
    pairs = [(i, j) for i in range(len(ranks)) for j in range(len(ranks)) if ranks[i] < ranks[j]]
    if pairs:
        better, worse = zip(*pairs)
        gap = values[list(better)] - values[list(worse)]
        losses["preference"] = F.softplus(-gap).mean()
    return losses, len(pairs), len(winners)


def update(policy, entries):
    by_loss = defaultdict(list)
    by_source = defaultdict(int)
    pairs, positives = 0, 0
    contexts = [(case, entry["root"]["context"]) for _, case, entry in entries]
    for (edition, case, entry), hidden in zip(entries, policy.contexts(contexts)):
        root = entry["root"]
        state = {k: root[k] for k in ("view", "phase", "round", "recent", "blocked")}
        state["remaining"] = max(0., 1. - root["engine"]["ticks"] / root["limit"])
        projected = policy.output_adapter(hidden.float())
        frame = Frame(policy, case, state, policy.heads(case, state, projected))
        result, compared, winners = loss_for(frame, entry)
        for name, value in result.items():
            by_loss[name].append(value)
        by_source[f"{edition}/{root['phase']}"] += 1
        pairs += compared
        positives += winners
    means = {name: torch.stack(values).mean() for name, values in by_loss.items()}
    total = torch.stack([value * (0.35 if name == "preference" else 1.0) for name, value in means.items()]).sum()
    total.backward()
    stats = {"loss": {k: float(v.detach()) for k, v in means.items()}, "samples": {k: len(v) for k, v in by_loss.items()},
             "batch_sources": dict(by_source), "preference_pairs": pairs, "positive_alternatives": positives}
    return stats


def sizes_by_module(values):
    grouped = defaultdict(list)
    for name, value in values.items():
        if value is not None:
            grouped[kind(name)].append(value.detach().float().norm().square())
    return {module: float(torch.stack(grouped[module]).sum().sqrt()) if grouped[module] else 0.0 for module in MODULES}


def save_checkpoint(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(record, temporary)
    temporary.replace(path)


def stage(run, cfg, editions, updates, model, optimizer, params, rng, source):
    name = editions[-1]
    path = run / "checkpoints" / f"{name}.pt"
    compat = compatibility(cfg, source)
    checkpoint = inspect_checkpoint(path, cfg, source) if path.exists() else None
    if checkpoint:
        if checkpoint["targets"] != model.targets or checkpoint["editions"] != list(editions):
            raise ValueError("training lineage differs from saved checkpoint")
        model.load_extra(checkpoint["parameters"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        rng.setstate(checkpoint["rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if model.gpu:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        if checkpoint["complete"] and (run / "training" / f"{name}.json").exists():
            print(f"checkpoint already complete: {name}", flush=True)
            return path
    previous_events = [] if checkpoint is None else checkpoint["events"]
    elapsed_start = 0 if checkpoint is None else checkpoint["elapsed_ns"]
    baseline = model.extra_state() if checkpoint is None else checkpoint["baseline"]
    # CPU 训练时 clone 也必须保存阶段起点，避免张量与参数共享内存。
    baseline = {key: value.clone() for key, value in baseline.items()}
    corpus = Corpus(run, editions, model)
    settings = cfg["training"]
    if model.gpu:
        torch.cuda.reset_peak_memory_stats()
    started = monotonic_ns()
    model.train()
    model.qwen.eval()
    events = list(previous_events)
    for i in range(len(events), updates):
        tic = monotonic_ns()
        model.enable_lora(name != "initial" or i >= settings["adapter_after"])
        batch = corpus.batch(rng, settings["batch"], i, settings["previous_fraction"])
        optimizer.zero_grad(set_to_none=True)
        stats = update(model, batch)
        stats["grads"] = sizes_by_module({key: p.grad for key, p in params.items()})
        torch.nn.utils.clip_grad_norm_(params.values(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        stats["update"], stats["elapsed_ns"] = i + 1, monotonic_ns() - tic
        events.append(stats)
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == updates:
            print(f"train {name} {i + 1}/{updates}: {stats['loss']}, step {stats['elapsed_ns'] / 1e9:.3f}s", flush=True)
            parameters = model.extra_state()
            save_checkpoint(path, {"compatibility": compat, "parameters": parameters, "optimizer": optimizer.state_dict(),
                                   "stage": name, "editions": list(editions), "events": events, "baseline": baseline,
                                   "rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                                   "cuda_rng": torch.cuda.get_rng_state_all() if model.gpu else [],
                                   "targets": model.targets, "elapsed_ns": elapsed_start + monotonic_ns() - started,
                                   "complete": i + 1 == updates, "source": source,
                                   "gpu_peak_bytes": max(checkpoint.get("gpu_peak_bytes", 0) if checkpoint else 0,
                                                         torch.cuda.max_memory_allocated() if model.gpu else 0)})
    final = inspect_checkpoint(path, cfg, source)
    deltas = sizes_by_module({k: v - baseline[k] for k, v in final["parameters"].items()})
    summary = {"updates": updates, "delta_l2": deltas, "elapsed_s": final["elapsed_ns"] / 1e9,
               "gpu_peak_bytes": final["gpu_peak_bytes"], "events": events, "targets": model.targets,
               "trainable_parameters": sum(p.numel() for p in params.values()),
               "frozen_backbone_parameters": sum(p.numel() for k, p in model.named_parameters() if k not in params),
               "checkpoint_sha256": sha_file(path)}
    write(run / "training" / f"{name}.json", summary)
    if any(value <= 0 for value in deltas.values()):
        raise RuntimeError(f"one or more intended modules never changed: {deltas}")
    return path


def validate_fixed(run, cfg, model, checkpoint):
    name = checkpoint.stem
    path = run / "validation" / f"{name}.json"
    sha = sha_file(checkpoint)
    if path.exists():
        saved = read(path)
        if saved["checkpoint_sha256"] != sha:
            raise ValueError("validation checkpoint mismatch")
        return saved
    rows = []
    model.eval()
    with Bridge() as bridge:
        groups = read(run / "split.json")["groups"]["validation"][:cfg["measurement"]["validation_groups"]]
        for group in groups:
            scene = read(run / group["file"])
            episode = Episode(bridge, scene, cfg, cfg["measurement"]["seeds"][0], "D", model)
            result = episode.run()
            rows.append({"group": group["key"], "initial": result["initial"], "score": result["terminal"]["score"],
                         "deliverable": result["terminal"]["deliverable"], "unassigned": result["terminal"]["unassigned"],
                         "rounds": result["rounds"], "wall_s": episode.spent_ns() / 1e9,
                         "signature": signature(episode.trace), "routes": result["terminal"]["routes"]})
            bridge.call("close")
    record = {"stage": name, "checkpoint_sha256": sha, "rows": rows,
              "scope": "fixed_engine_ticks", "ticks": cfg["sampling"]["episode_ticks"]}
    write(path, record)
    print(f"validation {name}: deliverable {sum(row['deliverable'] for row in rows)}/{len(rows)}, "
          f"unassigned {sum(row['unassigned'] for row in rows)}", flush=True)
    return record


def train(run, cfg, model_dir, device):
    source = provenance()
    model = init_model(model_dir, cfg, device)
    params = {k: p for k, p in model.named_parameters() if not k.startswith("qwen.") or kind(k) == "lora" and k.rsplit(".", 1)[-1] in ("a", "b")}
    settings = cfg["training"]
    optimizer = torch.optim.AdamW([{"params": [p for k, p in params.items() if kind(k) != "lora"], "lr": settings["new_lr"]},
                                   {"params": [p for k, p in params.items() if kind(k) == "lora"], "lr": settings["adapter_lr"]}])
    rng = random.Random(cfg["seed"] + 789)
    names = ["initial", *(f"self{i + 1}" for i in range(settings["self_rounds"]))]
    validation = []
    for i, name in enumerate(names):
        if i:
            model.eval()
            collect(run, cfg, name, validation[-1]["checkpoint_sha256"], model)
        path = stage(run, cfg, names[:i + 1], settings["self_updates"] if i else settings["warm_updates"],
                     model, optimizer, params, rng, source)
        validation.append(validate_fixed(run, cfg, model, path))
    with Bridge() as bridge:
        ranks = [bridge.call("rank", scores=[row["score"] for row in group])
                 for group in zip(*(entry["rows"] for entry in validation))]
    totals = [sum(row[i] for row in ranks) for i in range(len(names))]
    hits = [sum(row["deliverable"] for row in entry["rows"]) for entry in validation]
    best = min(range(len(names)), key=lambda i: (-hits[i], totals[i], -i))
    selected = {"stage": names[best], "checkpoint": f"checkpoints/{names[best]}.pt", "sha256": validation[best]["checkpoint_sha256"],
                "validation_rank_sums": dict(zip(names, totals)), "validation_hits": dict(zip(names, hits)),
                "config_hash": digest(cfg), "source": source}
    write(run / "selected.json", selected)
    print(f"selected {selected['stage']}: hits={hits}, rank sums={totals}", flush=True)
    return selected


def dependency_compatibility(cfg, source):
    from . import dependency as dep

    return {"model": MODEL, "revision": REVISION, "base_sha256": MODEL_SHA256,
            "engine_revision": source["engine_revision"], "engine_hash": source["engine_hash"],
            "features": dep.FEATURES, "actions": dep.ACTIONS, "followup": dep.FOLLOWUP, "policy": cfg["policy"]}


def init_dependency_model(model_dir, cfg, device):
    from .model import DependencyPolicy

    torch.set_num_threads(1)
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    return DependencyPolicy(model_dir, cfg["policy"], device)


def load_dependency_model(model_dir, cfg, device, checkpoint, source):
    contents = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if contents["compatibility"] != dependency_compatibility(cfg, source) or not contents["complete"]:
        raise ValueError("incompatible or incomplete dependency checkpoint")
    policy = init_dependency_model(model_dir, cfg, device)
    if contents["targets"] != policy.targets:
        raise ValueError("dependency LoRA target list differs")
    policy.load_extra(contents["parameters"])
    return policy.eval()


class DependencyCorpus:
    def __init__(self, run, cfg, editions, policy):
        from . import dependency as dep
        from .dependency_scenes import permute_frozen

        self.groups = {}
        manifest = {row["file"]: row["version"] for row in read(run / "split.json")["groups"]["train"]}
        self.counts = {}
        for edition in editions:
            groups = defaultdict(list)
            counts = defaultdict(int)
            for path in sorted((run / "labels" / edition).glob("*.json.gz")):
                label = read(path)
                lineage = label["lineage"]
                if ((lineage["feature"], lineage["action"], lineage["followup"], lineage["sampling"])
                        != (dep.FEATURES, dep.ACTIONS, dep.FOLLOWUP, digest(cfg["sampling"]))
                        or manifest.get(label["source_file"]) != label["source_version"]):
                    raise ValueError("dependency labels differ from training lineage or split")
                original = read(run / label["source_file"])
                permuted, _ = permute_frozen(original, random.Random(label["mapping_seed"]))
                if permuted["version"] != label["version"]:
                    raise ValueError("dependency label object mapping changed")
                case = policy.prepare(permuted["frozen_request"], label["static"])
                for sample in label["groups"]:
                    phase = sample["state"]["phase"]
                    if phase not in dep.PHASES or sample["rollout"]["policy"] != dep.FOLLOWUP:
                        raise ValueError("unknown dependency stage or follow-up")
                    counts["branches"] += len(sample["alternatives"])
                    counts["states"] += 1
                    if dependency_targets(sample):
                        groups[phase].append((case, sample))
                        counts[phase] += 1
                    counts["primary_non_ties"] += len(set(sample["ranks"])) > 1
            if not groups:
                raise RuntimeError(f"no informative dependency labels for {edition}")
            self.groups[edition] = groups
            self.counts[edition] = dict(counts)

    def batch(self, rng, size, update):
        entries = []
        editions = list(self.groups)
        for offset in range(size):
            edition = editions[(update + offset) % len(editions)]
            phases = sorted(self.groups[edition])
            phase = phases[(update * size + offset) % len(phases)]
            case, sample = rng.choice(self.groups[edition][phase])
            permutation = list(range(len(sample["ranks"])))
            rng.shuffle(permutation)
            view = sample["state"]
            state = {**view, "candidates": [view["candidates"][i] for i in permutation]}
            remap = {old: new for new, old in enumerate(permutation)}
            pairs = [(remap[w], remap[l], weight) for w, l, weight in dependency_targets(sample)]
            entries.append((case, state, pairs))
        return entries


def dependency_targets(sample):
    ranks, outcomes = sample["ranks"], sample["alternatives"]
    pairs = []
    for i, j in ((i, j) for i in range(len(ranks)) for j in range(i + 1, len(ranks))):
        if ranks[i] != ranks[j]:
            ordered = (i, j) if ranks[i] < ranks[j] else (j, i)
            pairs.append((*ordered, 1.0))
        elif not outcomes[i]["delivered"] and not outcomes[j]["delivered"]:
            a, b = outcomes[i]["score"], outcomes[j]["score"]
            if a != b:
                ordered = (i, j) if a > b else (j, i)
                pairs.append((*ordered, .12))
    return pairs


def fit_dependency(run, cfg, model_dir, device, source, edition, *, parent=None):
    dependency = dependency_compatibility(cfg, source)
    path = run / "checkpoints" / f"{edition}.pt"
    if path.exists():
        report = read(run / "training" / f"{edition}.json")
        if (report["checkpoint_sha256"] != sha_file(path) or report["compatibility"] != dependency
                or report["config_sha256"] != digest(cfg)
                or report["parent_sha256"] != (sha_file(parent) if parent else None)):
            raise ValueError("saved dependency training lineage differs")
        return path
    policy = (load_dependency_model(model_dir, cfg, device, parent, source) if parent
              else init_dependency_model(model_dir, cfg, device))
    policy.enable_lora(True)
    settings = cfg["training"]
    editions = ("initial", "self", "focus") if edition == "focus" else ("initial", edition) if parent else (edition,)
    corpus = DependencyCorpus(run, cfg, editions, policy)
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in params.items() if kind(n) != "lora"], "lr": settings["new_lr"]},
        {"params": [p for n, p in params.items() if kind(n) == "lora"], "lr": settings["adapter_lr"]},
    ])
    initial = {key: value.clone() for key, value in policy.extra_state().items()}
    rng = random.Random(cfg["seed"] + bool(parent))
    updates = settings["self_updates" if parent else "initial_updates"]
    if edition == "focus":
        updates //= 2
    records = []
    peak = {}
    started = monotonic_ns()
    policy.reset_memory()
    for update in range(updates):
        entries = corpus.batch(rng, settings["batch"], update)
        logits = policy.logits([(case, state) for case, state, _ in entries])
        losses = []
        for logit, (_, _, pairs) in zip(logits, entries):
            winners, losers, weights = zip(*pairs)
            w = logit.new_tensor(weights)
            losses.append((F.softplus(-(logit[list(winners)] - logit[list(losers)])) * w).mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 2.0))
        value = float(loss.detach())
        if not np.isfinite([value, grad]).all() or grad <= 0:
            raise RuntimeError("dependency training did not yield a finite, nonzero update")
        if update == 0 or update + 1 == updates:
            peak[str(update + 1)] = sizes_by_module({n: p.grad for n, p in params.items() if p.grad is not None})
        optimizer.step()
        records.append({"update": update + 1, "loss": value, "gradient": grad,
                        "pairs": sum(len(e[2]) for e in entries)})
        if (update + 1) % 20 == 0 or update + 1 == updates:
            print(f"{edition} update {update + 1}/{updates}: loss={value:.5f} gradient={grad:.4f}", flush=True)
    final = policy.extra_state()
    changes = sizes_by_module({key: value.float() - initial[key].float() for key, value in final.items()})
    if any(changes[module] <= 0 for module in ("relations", "input_adapter", "output_adapter", "lora", "preference")):
        raise RuntimeError("a dependency decision module did not update")
    probe_case, probe_state, _ = corpus.batch(random.Random(40), 1, 0)[0]
    before_reload = policy.choose(probe_case, probe_state, defaultdict(int))
    memory = policy.memory()
    checkpoint = {"compatibility": dependency, "parameters": final, "targets": policy.targets,
                  "optimizer": optimizer.state_dict(), "complete": True, "updates": updates}
    candidate_path = path.with_name(f"{path.stem}-reload.pt")
    save_checkpoint(candidate_path, checkpoint)
    restored = load_dependency_model(model_dir, cfg, device, candidate_path, source)
    after_reload = restored.choose(probe_case, probe_state, defaultdict(int))
    reload_delta = max(abs(a - b) for a, b in zip(before_reload, after_reload))
    if reload_delta > 1e-3 or max(range(len(before_reload)), key=before_reload.__getitem__) != max(
        range(len(after_reload)), key=after_reload.__getitem__
    ):
        raise RuntimeError(f"dependency logits or selected action changed after reload: delta={reload_delta:.6f}")
    candidate_path.replace(path)
    report = {"compatibility": dependency, "config_sha256": digest(cfg), "updates": records, "editions": list(editions),
              "label_counts": corpus.counts, "gradient_by_module": peak, "parameter_delta": changes,
              "trainable_parameters": sum(p.numel() for p in params.values()), "gpu": memory,
              "seconds": (monotonic_ns() - started) / 1e9, "checkpoint_sha256": sha_file(path),
              "parent_sha256": sha_file(parent) if parent else None, "reload_max_delta": reload_delta,
              "reload_logits": after_reload}
    write(run / "training" / f"{edition}.json", report)
    return path
