"""One Qwen context for preparation priorities and all batch-to-vehicle affinities."""

from collections import defaultdict
from random import Random
from time import monotonic_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .bridge import Bridge
from .dependency_scenes import offline_verify
from .io import MODEL, MODEL_SHA256, REVISION, digest, read, write
from .model import DependencyPolicy, Policy, mlp, timed
from .shift_features import ACTIONS, FEATURES, shift_features, units
from .training import kind, save_checkpoint, sha_file, sizes_by_module

LABELS = "independent-witness-affinity-and-time-v1"


def average(mask, values):
    weights = mask.float()
    return (weights @ values) / weights.sum(dim=1, keepdim=True).clamp_min(1)


class ShiftRelations(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.batch = mlp(14, width, width)
        self.preparation = mlp(10, width, width)
        self.resource = mlp(10, width, width)
        self.batch_context = mlp(3 * width + 8, width, width)
        self.preparation_context = mlp(3 * width, width, width)
        self.resource_context = mlp(3 * width, width, width)

    def forward(self, case, _):
        batches = self.batch(case["batch"])
        prep = self.preparation(case["prep"])
        agents = self.resource(case["resource"])
        allowed, links, prep_allowed = (case[k] for k in ("allowed", "links", "prep_allowed"))
        pair_mean = (case["pairs"] * allowed[..., None]).sum(dim=1) / allowed.sum(dim=1, keepdim=True).clamp_min(1)
        contextual = torch.cat((
            self.batch_context(torch.cat((batches, average(allowed, agents), average(links, prep), pair_mean), dim=1)),
            self.preparation_context(torch.cat((prep, average(links.T, batches), average(prep_allowed, agents)), dim=1)),
            self.resource_context(torch.cat((agents, average(allowed.T, batches), average(prep_allowed.T, prep)), dim=1)),
        ))
        # Every predicted action is also conditioned on the final token, whose
        # causal attention covers the complete shift.
        return torch.cat((contextual, contextual.mean(dim=0, keepdim=True)))


class ShiftPolicy(Policy):
    def __init__(self, model_dir, cfg, device):
        torch.set_num_threads(1)
        torch.manual_seed(cfg["seed"])
        super().__init__(model_dir, cfg["policy"], device, relations=ShiftRelations)

    def build_heads(self, d):
        self.preference_query = mlp(d * 2, d, d)
        self.preference_agent = mlp(d * 2, d, d)
        self.preference_geometry = mlp(8, d, 1)
        self.preference_prepare = mlp(d * 2, d, 1)

    def frame(self, data):
        return {key: torch.as_tensor(data[key], device=self.device) for key in
                ("batch", "prep", "resource", "pairs", "allowed", "links", "prep_allowed")}

    reset_memory = DependencyPolicy.reset_memory
    memory = DependencyPolicy.memory

    def decode(self, frame, hidden):
        vectors = self.output_adapter(hidden.float())
        n = len(frame["batch"])
        end = n + len(frame["prep"])
        joined = torch.cat((vectors[:-1], vectors[-1:].expand(len(vectors) - 1, -1)), dim=1)
        batches = self.preference_query(joined[:n])
        vehicles = self.preference_agent(joined[end:])
        scores = (batches @ vehicles.T) / batches.shape[-1] ** 0.5
        scores += self.preference_geometry(frame["pairs"]).squeeze(-1)
        priority = self.preference_prepare(joined[n:end]).flatten()
        return scores.masked_fill(~frame["allowed"], -10000), priority

    @torch.inference_mode()
    def decide(self, request, static, metrics, *, search_context=False):
        before = monotonic_ns()
        data = shift_features(request, static)
        frame = self.frame(data)
        metrics["encoding_ns"] += monotonic_ns() - before
        hidden, = self.contexts([(frame, None)], metrics)
        scores, priority = timed(metrics, "heads", lambda: self.decode(frame, hidden), gpu=self.gpu)
        metrics["head_calls"] += 1
        started = monotonic_ns()
        values = scores.float().cpu().numpy()
        times = priority.float().cpu().numpy()
        if not np.isfinite(values).all() or not np.isfinite(times).all():
            raise ValueError("nonfinite whole-shift prediction")
        ranks = np.argsort(-values, axis=1, kind="stable")
        prediction = {
            "preparation": [data["preparation"][i] for i in np.argsort(times, kind="stable")],
            "vehicles": [[g, [data["agents"][j] for j in ranks[i] if data["allowed"][i, j]]]
                         for i, g in enumerate(data["groups"])],
        }
        metrics["prediction_decode_ns"] += monotonic_ns() - started
        context = None
        if search_context:
            context = timed(metrics, "search_context", lambda: self.output_adapter(hidden[-1].float()), gpu=self.gpu)
        return prediction, context

    def choose(self, request, static, metrics):
        prediction, _ = self.decide(request, static, metrics)
        return prediction


def compatibility(cfg, source):
    return {"model": MODEL, "revision": REVISION, "base_sha256": MODEL_SHA256,
            "engine_revision": source["engine_revision"], "engine_hash": source["engine_hash"],
            "features": FEATURES, "actions": ACTIONS, "labels": LABELS, "policy": cfg["policy"]}


def load(model_dir, cfg, device, path, source):
    record = torch.load(path, weights_only=True, map_location="cpu")
    if not record["complete"] or record["compatibility"] != compatibility(cfg, source):
        raise ValueError("incompatible whole-shift model")
    policy = ShiftPolicy(model_dir, cfg, device)
    if record["targets"] != policy.targets:
        raise ValueError("different whole-shift adapter targets")
    policy.load_extra(record["parameters"])
    return policy.eval()


def pack_witnesses(run, split, policy):
    ready = []
    with Bridge() as bridge:
        for item in split["groups"]["train"]:
            scene = read(run / item["file"])
            request, version = scene["frozen_request"], scene["version"]
            certificate = read(run / "certificates" / (item["key"] + ".json.gz"))
            if digest(certificate) != item["certificate_sha256"] or certificate["version"] != version:
                raise ValueError("training certificate does not match the frozen request")
            static = bridge.call("load_frozen", version=version, request=request)
            data = shift_features(request, static)
            bridge.call("close")
            indices = {a: i for i, a in enumerate(data["agents"])}
            targets = np.zeros_like(data["allowed"])
            starts = []
            for witness in certificate["witnesses"]:
                routes = witness["routes"]
                proof, times = offline_verify(
                    bridge, request, {"routes": [{"agent": a, "tickets": stops}
                                                 for a, stops in enumerate(routes) if stops]}, version)
                if not proof["deliverable"] or proof["score"] != witness["score"]:
                    raise ValueError("invalid teacher witness")
                owner = {t: indices[a] for a, stops in enumerate(routes) for t in stops}
                starts.append({s["ticket"]: s["start"] for r in times["routes"] for s in r["stops"]})
                for i, g in enumerate(data["groups"]):
                    targets[i, owner[g]] = True
            if not targets.any(axis=1).all() or (targets & ~data["allowed"]).any():
                raise ValueError("teacher chose a vehicle outside the compiled candidate mask")
            priorities = units(np.mean([[s[t] for t in data["preparation"]] for s in starts], axis=0) - data["origin"])
            ready.append((item["version"], policy.frame(data),
                          torch.as_tensor(targets, device=policy.device),
                          torch.as_tensor(priorities.astype(np.float32), device=policy.device)))
    return ready


def fit(run, prior, cfg, split, source, model_dir, device):
    checkpoint = run / "checkpoints/shift.pt"
    if checkpoint.exists():
        raise ValueError("use a new run directory to train a replacement checkpoint")
    old_path = prior / "checkpoints/self.pt"
    old_sha = sha_file(old_path)
    if old_sha != read(prior / "frozen.json")["checkpoint_sha256"]:
        raise ValueError("the archive Qwen warm-start digest differs")
    ancestor = torch.load(old_path, weights_only=True, map_location="cpu")
    policy = ShiftPolicy(model_dir, cfg, device)
    if not ancestor["complete"] or ancestor["targets"] != policy.targets:
        raise ValueError("the archived LoRA targets are incompatible")
    warm = {name: value.clone() for name, value in policy.extra_state().items()}
    for name in warm:
        if name.startswith("qwen."):
            warm[name] = ancestor["parameters"][name]
    policy.load_extra(warm)
    policy.enable_lora(True)
    examples = pack_witnesses(run, split, policy)
    settings = cfg["training"]
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in params.items() if kind(name) != "lora"], "lr": settings["new_lr"]},
        {"params": [p for name, p in params.items() if kind(name) == "lora"], "lr": settings["adapter_lr"]},
    ])
    rng = Random(cfg["seed"])
    start = monotonic_ns()
    records = []
    policy.reset_memory()
    for step in range(settings["updates"]):
        batch = rng.sample(examples, settings["batch"])
        hidden = policy.contexts([(f, None) for _, f, _, _ in batch])
        losses = []
        for (_, frame, desired, prep), vectors in zip(batch, hidden):
            scores, priorities = policy.decode(frame, vectors)
            assignment = (scores.logsumexp(dim=1) - scores.masked_fill(~desired, -10000).logsumexp(dim=1)).mean()
            ordering = F.smooth_l1_loss(priorities, prep)
            losses.append(assignment + 0.7 * ordering)
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(list(params.values()), 2.0))
        value = float(loss.detach())
        if not np.isfinite([grad, value]).all() or grad <= 0:
            raise RuntimeError("whole-shift training did not yield a finite nonzero update")
        optimizer.step()
        records.append({"step": step + 1, "loss": value, "gradient": grad})
        if (step + 1) % 16 == 0:
            print(f"shift step {step + 1}/{settings['updates']} loss={value:.4f} grad={grad:.4f}", flush=True)
    final = policy.extra_state()
    changes = sizes_by_module({k: v.float() - warm[k].float() for k, v in final.items()})
    heads = {name: float((v.float() - warm[name].float()).norm()) for name, v in final.items()
             if name.startswith("preference_")}
    if any(changes[k] <= 0 for k in ("relations", "input_adapter", "output_adapter", "lora")) or not all(heads.values()):
        raise RuntimeError("a whole-shift decision module did not update")
    peak = policy.memory()
    temporary = checkpoint.with_name("shift-reload.pt")
    save_checkpoint(temporary, {"compatibility": compatibility(cfg, source), "parameters": final,
                                "targets": policy.targets, "updates": settings["updates"], "complete": True})
    probe = read(run / split["groups"]["train"][0]["file"])
    with Bridge() as bridge:
        static = bridge.call("load_frozen", version=probe["version"], request=probe["frozen_request"])
        first = policy.choose(probe["frozen_request"], static, defaultdict(int))
        other = load(model_dir, cfg, device, temporary, source)
        second = other.choose(probe["frozen_request"], static, defaultdict(int))
        if first != second:
            raise RuntimeError("whole-shift preparation or vehicle ranking changed after reload")
    temporary.replace(checkpoint)
    write(run / "training.json", {"checkpoint": sha_file(checkpoint), "parent": old_sha,
                                  "compatibility": compatibility(cfg, source), "train_versions": [r[0] for r in examples],
                                  "updates": records, "parameter_delta": changes, "heads": heads,
                                  "reload_prediction": digest(second), "seconds": (monotonic_ns() - start) / 1e9,
                                  "peak": peak, "trainable": sum(p.numel() for p in params.values())})
