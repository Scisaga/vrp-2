"""Paired branch labels and an independently reloadable Qwen tail policy."""

import random
from collections import Counter, defaultdict
from time import monotonic_ns

import numpy as np
import torch
from torch.nn import functional as F

from . import tail_decision as tail
from .io import MODEL, MODEL_SHA256, REVISION, digest, read, write
from .model import DependencyPolicy
from .tail_features import TailFeatures
from .training import dependency_compatibility, kind, save_checkpoint, sha_file, sizes_by_module


def compatibility(cfg, source):
    return {"model": MODEL, "revision": REVISION, "base_sha256": MODEL_SHA256,
            "engine_revision": source["engine_revision"], "engine_hash": source["engine_hash"],
            "features": tail.FEATURES, "actions": tail.ACTIONS, "labels": tail.LABELS,
            "policy": cfg["policy"]}


class TailPolicy(DependencyPolicy):
    def __init__(self, model_dir, cfg, device):
        torch.set_num_threads(1)
        torch.manual_seed(cfg["seed"])
        super().__init__(model_dir, cfg["policy"], device)
        self.case = TailFeatures(self.device)

    def choose(self, state, metrics):
        return super().choose(self.case, state, metrics)


def load(model_dir, cfg, device, checkpoint, source):
    record = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not record["complete"] or record["compatibility"] != compatibility(cfg, source):
        raise ValueError("incompatible tail policy checkpoint")
    model = TailPolicy(model_dir, cfg, device)
    if model.targets != record["targets"]:
        raise ValueError("tail checkpoint has different LoRA targets")
    model.load_extra(record["parameters"])
    return model.eval()


def load_timed(model_dir, cfg, device, checkpoint, source):
    started = monotonic_ns()
    model = load(model_dir, cfg, device, checkpoint, source)
    if model.gpu:
        torch.cuda.synchronize(model.device)
    return model, sha_file(checkpoint), monotonic_ns() - started


def preferences(branches):
    pairs = []
    for i, a in enumerate(branches):
        for j in range(i + 1, len(branches)):
            b = branches[j]
            if a["delivered"] != b["delivered"]:
                pairs.append((i, j, 1.0) if a["delivered"] else (j, i, 1.0))
            elif a["delivered"]:
                # Avoid learning timer jitter at the submillisecond scale.
                time_diff = a["first_verified_ns"] - b["first_verified_ns"]
                if abs(time_diff) >= 1_000_000:
                    pairs.append((i, j, 0.55) if time_diff < 0 else (j, i, 0.55))
                elif a["score"] != b["score"]:
                    pairs.append((i, j, 0.28) if a["score"] > b["score"] else (j, i, 0.28))
            elif a["legal"] != b["legal"]:
                pairs.append((i, j, 0.35) if a["legal"] else (j, i, 0.35))
            elif a["legal"] and a["score"] != b["score"]:
                pairs.append((i, j, 0.10) if a["score"] > b["score"] else (j, i, 0.10))
    return pairs


def corpus(run, editions, known):
    samples, stats = [], {}
    for edition in editions:
        counters = Counter()
        for path in sorted((run / "labels" / edition).glob("*.json.gz")):
            row = read(path)
            if row["version"] not in known or row["labels"] != tail.LABELS:
                raise ValueError(f"unexpected training group or label version in {path.name}")
            context, labels = row["context"], row["branches"]
            if len(labels) != len(context["candidates"]) or [b["id"] for b in labels] != list(range(len(labels))):
                raise ValueError("branch results do not match the candidate menu")
            pairs = preferences(labels)
            counters["states"] += 1
            counters["branches"] += len(labels)
            counters["from_model"] += row.get("from_model", False)
            counters["global_success"] += sum(b["delivered"] for b in labels)
            counters["legal_repair"] += sum(b["legal"] for b in labels)
            counters["genuine_half_states"] += row["genuine"] and context["coverage"]["partial_entered"] > 0
            if pairs:
                counters["informative"] += 1
                samples.append((edition, context, pairs, any(b["delivered"] for b in labels)))
        stats[edition] = dict(counters)
        if not counters["informative"]:
            raise RuntimeError(f"no informative tail decisions in {edition}")
    return samples, stats


def train(run, prior, cfg, source, model_dir, device, stage, known):
    parent = (prior / "checkpoints/self.pt") if stage == "initial" else (run / "checkpoints/initial.pt")
    parent_sha = sha_file(parent)
    output = run / "checkpoints" / f"{stage}.pt"
    edition = ("initial",) if stage == "initial" else ("initial", "self")
    examples, counts = corpus(run, edition, known)
    labels_hash = digest([(name, digest(context), digest(pairs)) for name, context, pairs, _ in examples])
    fingerprint = digest([compatibility(cfg, source), cfg["training"], parent_sha, labels_hash])
    report = run / "training" / f"{stage}.json"
    if output.exists():
        record = read(report)
        if record["fingerprint"] != fingerprint or record["checkpoint"] != sha_file(output):
            raise ValueError("tail training checkpoint lineage differs")
        return output
    if stage == "initial":
        if parent_sha != read(prior / "frozen.json")["checkpoint_sha256"]:
            raise ValueError("warm start differs from the archived dependency checkpoint")
        old = torch.load(parent, map_location="cpu", weights_only=True)
        base = read("configs/dependency-first-feasible.json")
        if not old["complete"] or old["compatibility"] != dependency_compatibility(base, source):
            raise ValueError("warm start is incompatible with the running Qwen/engine")
        policy = TailPolicy(model_dir, cfg, device)
        if old["targets"] != policy.targets:
            raise ValueError("old and new adapters target different Qwen layers")
        policy.load_extra(old["parameters"])
    else:
        policy = load(model_dir, cfg, device, parent, source)
    policy.enable_lora(True)
    settings = cfg["training"]
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in params.items() if kind(name) != "lora"], "lr": settings["new_lr"]},
        {"params": [p for name, p in params.items() if kind(name) == "lora"], "lr": settings["adapter_lr"]},
    ])
    initial = {k: t.clone() for k, t in policy.extra_state().items()}
    updates = settings["initial_updates"] if stage == "initial" else settings["self_updates"]
    rng = random.Random(cfg["seed"] + int(stage == "self"))
    self_examples = [e for e in examples if e[0] == "self"]
    positive = [e for e in examples if e[3]]
    steps, gradients = [], {}
    started = monotonic_ns()
    policy.reset_memory()
    for update in range(updates):
        chosen = []
        for index in range(settings["batch"]):
            source_rows = (self_examples if index == 0 and self_examples
                           else positive if update % 2 == 0 and positive else examples)
            chosen.append(rng.choice(source_rows))
        logits = policy.logits([(policy.case, context) for _, context, _, _ in chosen])
        losses = []
        for logit, (_, _, pairs, _) in zip(logits, chosen):
            selected = rng.sample(pairs, min(len(pairs), 384))
            wins, losses_idx, weights = zip(*selected)
            difference = logit[list(wins)] - logit[list(losses_idx)]
            losses.append((F.softplus(-difference) * logit.new_tensor(weights)).mean())
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 2.0))
        scalar = float(loss.detach())
        if not np.isfinite([scalar, grad]).all() or grad <= 0:
            raise RuntimeError("tail training did not produce a finite nonzero gradient")
        if update in (0, updates - 1):
            gradients[str(update + 1)] = sizes_by_module({n: p.grad for n, p in params.items() if p.grad is not None})
        optimizer.step()
        steps.append({"update": update + 1, "loss": scalar, "gradient": grad})
        if (update + 1) % 16 == 0 or update + 1 == updates:
            print(f"{stage} step {update + 1}/{updates} loss={scalar:.5f} grad={grad:.4f}", flush=True)
    final = policy.extra_state()
    changes = sizes_by_module({name: t.float() - initial[name].float() for name, t in final.items()})
    if any(changes[module] <= 0 for module in ("relations", "input_adapter", "output_adapter", "preference", "lora")):
        raise RuntimeError("a tail model module did not update")
    context = (positive[0] if positive else examples[0])[1]
    before = policy.choose(context, defaultdict(int))
    peak = policy.memory()
    temporary = output.with_name(f"{stage}-reload.pt")
    save_checkpoint(temporary, {"compatibility": compatibility(cfg, source), "targets": policy.targets,
                                "parameters": final, "complete": True, "updates": updates,
                                "parent": parent_sha, "labels_hash": labels_hash})
    restored = load(model_dir, cfg, device, temporary, source)
    after = restored.choose(context, defaultdict(int))
    error = max(abs(a - b) for a, b in zip(before, after))
    if error > 1e-3 or tail.model_order(context, before) != tail.model_order(context, after):
        raise RuntimeError(f"tail logits or order changed after reload: {error:.6f}")
    temporary.replace(output)
    write(report, {"checkpoint": sha_file(output), "fingerprint": fingerprint, "parent": parent_sha,
                   "compatibility": compatibility(cfg, source), "labels_hash": labels_hash, "counts": counts,
                   "updates": steps, "gradient_by_module": gradients, "parameter_delta": changes,
                   "gpu": peak, "reload_max_delta": error, "reload_order": tail.model_order(context, after),
                   "trainable_parameters": sum(p.numel() for p in params.values()),
                   "seconds": (monotonic_ns() - started) / 1e9})
    return output
