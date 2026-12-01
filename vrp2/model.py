"""有向关系编码、Qwen 文本骨干与结构化动作。"""

from math import isfinite
from time import monotonic_ns

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

from .features import (DEPENDENCY_ACTION, DEPENDENCY_EDGE, DEPENDENCY_GLOBAL, DEPENDENCY_LOAD, DEPENDENCY_NODE,
                       GLOBAL_STEP, RESOURCE_EDGE, RESOURCE_STATIC, ROUTE_STEP, SLOT_FEATURE,
                       TASK_EDGE, TASK_STATIC, TASK_STEP, DependencyFeatures, SceneFeatures)
from .io import REVISION


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class LowRank(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.normal_(self.a, std=0.02)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


class Relations(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ticket = mlp(TASK_STATIC + TASK_STEP, width, width)
        self.resource = mlp(RESOURCE_STATIC + ROUTE_STEP, width, width)
        self.route = mlp(ROUTE_STEP, width, width)
        self.global_ = mlp(GLOBAL_STEP, width, width)
        self.tt = mlp(TASK_EDGE + width, width, width)
        self.ta = mlp(RESOURCE_EDGE + width * 2, width, width)
        self.ticket_pool = mlp(width * 3, width, width)
        self.resource_pool = mlp(width * 2, width, width)

    def forward(self, case, state):
        td, rd, g = case.dynamic(state)
        t = self.ticket(torch.cat((case.tasks, td), -1))
        a = self.resource(torch.cat((case.resources, rd), -1))
        tt = self.tt(torch.cat((case.task_edges, t[None, :, :].expand(case.nt, -1, -1)), -1))
        ta = self.ta(torch.cat((case.resource_edges, t[:, None, :].expand(-1, case.na, -1),
                                a[None, :, :].expand(case.nt, -1, -1)), -1))
        ticket = self.ticket_pool(torch.cat((t, tt.mean(1), ta.mean(1)), -1))
        resource = self.resource_pool(torch.cat((a, ta.mean(0)), -1))
        return torch.cat((self.global_(g)[None, :], resource, self.route(rd), ticket), 0)


def timed(metrics, key, function, *, gpu=False):
    if metrics is None:
        return function()
    started = monotonic_ns()
    if gpu:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
    result = function()
    if gpu:
        end.record()
        end.synchronize()
        metrics[f"{key}_gpu_ns"] += round(start.elapsed_time(end) * 1_000_000)
    metrics[f"{key}_ns"] += monotonic_ns() - started
    return result


class Policy(nn.Module):
    def __init__(self, model_dir, settings, device="cuda", *, relations=Relations):
        super().__init__()
        self.device = torch.device(device)
        self.gpu = self.device.type == "cuda"
        self.dtype = torch.bfloat16 if self.gpu else torch.float32
        if (model_dir / "revision").read_text().strip() != REVISION:
            raise ValueError("Qwen model revision mismatch")
        config = Qwen3_5Config.from_pretrained(model_dir, local_files_only=True).text_config
        config._attn_implementation = "sdpa"
        self.qwen = Qwen3_5TextModel(config)
        prefix = "model.language_model."
        shards = sorted(model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError("Qwen safetensors shard missing")
        weights = {}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as source:
                for key in source.keys():
                    if key.startswith(prefix):
                        weights[key.removeprefix(prefix)] = source.get_tensor(key)
        self.qwen.load_state_dict(weights, strict=True, assign=True)
        self.qwen.to(self.device, self.dtype).requires_grad_(False)
        self.targets = []
        for name, module in list(self.qwen.named_modules()):
            if isinstance(module, nn.Linear) and name.endswith(("self_attn.q_proj", "self_attn.v_proj", "linear_attn.in_proj_qkv")):
                parent, attr = name.rsplit(".", 1)
                setattr(self.qwen.get_submodule(parent), attr, LowRank(module, settings["rank"]))
                self.targets.append(name)
        if not self.targets:
            raise RuntimeError("no matching Qwen adapter targets")
        self.enable_lora(False)

        d = settings["width"]
        self.settings = settings
        self.relations = relations(d)
        self.input_adapter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.hidden_size))
        self.output_adapter = nn.Sequential(nn.Linear(config.hidden_size, d), nn.LayerNorm(d))
        self.build_heads(d)
        self.to(self.device)
        self.qwen.eval()

    def build_heads(self, d):
        self.fresh_task = mlp(d * 2 + TASK_STEP, d, d)
        self.fresh_resource = mlp(d * 3 + ROUTE_STEP, d, d)
        self.fresh_global = mlp(d + GLOBAL_STEP, d, d)
        self.insert_task = mlp(d * 2, d, 1)
        self.insert_agent = mlp(d * 2 + RESOURCE_EDGE + 3, d, 1)
        self.insert_position = mlp(d * 2 + SLOT_FEATURE, d, d)
        self.slot_logit = nn.Linear(d, 1)
        self.remove_count = mlp(d, d, 9)
        self.remove_ticket = mlp(d * 2, d, 1)
        self.removed_repr = mlp(d * 2 + 1, d, d)
        self.preference = mlp(d, d, 1)

    def enable_lora(self, enabled):
        for layer in self.qwen.modules():
            if isinstance(layer, LowRank):
                layer.a.requires_grad_(enabled)
                layer.b.requires_grad_(enabled)

    def prepare(self, scene, static):
        return SceneFeatures(scene, static, self.device)

    def contexts(self, batch, metrics=None):
        def relation_tokens():
            tokens = [self.input_adapter(self.relations(case, state)) * 0.04 for case, state in batch]
            size = max(map(len, tokens))
            values = torch.stack([F.pad(token, (0, 0, 0, size - len(token))) for token in tokens])
            lengths = [len(token) for token in tokens]
            valid = torch.arange(size, device=self.device)[None, :] < torch.tensor(lengths, device=self.device)[:, None]
            return values.to(self.dtype), valid, lengths

        inputs, valid, lengths = timed(metrics, "relations", relation_tokens, gpu=self.gpu)
        grouped = {}
        for i, size in enumerate(lengths):
            grouped.setdefault(size, []).append(i)
        output = [None] * len(lengths)
        for size, indices in grouped.items():
            # 裁掉本组的无效位置，避免混合注意力按填充长度选择不同的数值路径。
            positions = torch.arange(size, device=self.device).expand(len(indices), -1)
            embeds, mask = inputs[indices, :size], valid[indices, :size]
            if metrics is not None:
                metrics["backbone_calls"] += 1
            hidden = timed(metrics, "backbone", lambda: self.qwen(inputs_embeds=embeds, attention_mask=mask,
                                                               position_ids=positions, use_cache=False).last_hidden_state, gpu=self.gpu)
            for i, value in zip(indices, hidden):
                output[i] = value
        return output

    @torch.inference_mode()
    def context(self, case, state, ablation, metrics):
        hidden = self.contexts([(case, state)], metrics)[0]
        if ablation == "zero":
            hidden = torch.zeros_like(hidden)
        return timed(metrics, "relations", lambda: self.output_adapter(hidden.float()), gpu=self.gpu)

    def heads(self, case, state, context):
        td, rd, g = case.dynamic(state)
        a = case.na
        glob = self.fresh_global(torch.cat((context.mean(0), g)))
        ticket = self.fresh_task(torch.cat((context[1 + 2 * a:], glob.expand(case.nt, -1), td), -1))
        resource = self.fresh_resource(torch.cat((context[1:1 + a], context[1 + a:1 + 2 * a],
                                                  glob.expand(a, -1), rd), -1))
        return ticket, resource, glob

    @torch.inference_mode()
    def step(self, case, state, context, metrics):
        metrics["head_calls"] += 1
        return Frame(self, case, state, timed(metrics, "heads", lambda: self.heads(case, state, context),
                                             gpu=self.gpu), metrics)

    def extra_state(self):
        return {name: value.detach().cpu() for name, value in self.named_parameters()
                if not name.startswith("qwen.") or name.rsplit(".", 1)[-1] in ("a", "b")}

    def load_extra(self, values):
        params = dict(self.named_parameters())
        expected = set(self.extra_state())
        if set(values) != expected:
            raise ValueError("checkpoint module set mismatch")
        with torch.no_grad():
            for name, value in values.items():
                if params[name].shape != value.shape:
                    raise ValueError(f"checkpoint tensor shape mismatch: {name}")
                params[name].copy_(value)


class Frame:
    def __init__(self, policy, case, state, embeddings, metrics=None):
        self.policy, self.case, self.state, self.metrics = policy, case, state, metrics
        self.t, self.a, self.g = embeddings

    def task_logits(self, valid):
        return self.policy.insert_task(torch.cat((self.t[valid], self.g.expand(len(valid), -1)), -1)).flatten()

    def insertion(self, task, slots):
        policy, case = self.policy, self.case
        agents, positions = case.positions(task, slots, self.state)
        # 只在存在改善位置的资源中归一化概率，位置仍完整枚举。
        group = {}
        for i, a in enumerate(agents.tolist()):
            group.setdefault(a, []).append(i)
        keys = list(group)
        first = [indices[0] for indices in group.values()]
        by_agent = policy.insert_agent(torch.cat((self.t[task].expand(len(keys), -1), self.a[keys],
                                                  case.resource_edges[task, keys], positions[first, -3:]), -1)).flatten()
        actions = policy.insert_position(torch.cat((self.t[task].expand(len(slots), -1), self.a[agents], positions), -1))
        location = policy.slot_logit(actions).flatten()
        return keys, group, by_agent, location, actions

    def removal(self, movable, counts):
        quantities = self.policy.remove_count(self.g)[counts]
        tickets = self.policy.remove_ticket(torch.cat((self.t[movable], self.g.expand(len(movable), -1)), -1)).flatten()
        return quantities, tickets

    @torch.inference_mode()
    def task(self, valid):
        return timed(self.metrics, "heads", lambda: valid[self.task_logits(valid).argmax().item()], gpu=self.policy.gpu)

    @torch.inference_mode()
    def insert(self, task, slots):
        def choose():
            keys, group, by_agent, location, _ = self.insertion(task, slots)
            choices = group[keys[by_agent.argmax().item()]]
            return slots[choices[location[choices].argmax().item()]]

        return timed(self.metrics, "heads", choose, gpu=self.policy.gpu)

    @torch.inference_mode()
    def remove(self, movable, counts):
        def choose():
            sizes, logits = self.removal(movable, counts)
            k = counts[sizes.argmax().item()]
            return sorted(movable[i] for i in logits.topk(k).indices.tolist())

        return timed(self.metrics, "heads", choose, gpu=self.policy.gpu)


class DependencyRelations(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.global_ = mlp(DEPENDENCY_GLOBAL, width, width)
        self.nodes = mlp(DEPENDENCY_NODE, width, width)
        self.edges = mlp(DEPENDENCY_EDGE, width, width)
        self.loads = mlp(DEPENDENCY_LOAD, width, width)
        self.action = mlp(DEPENDENCY_ACTION + 3 * width, width, width)

    def pool(self, module, rows):
        values, lengths = rows
        encoded = module(values)
        sums = torch.segment_reduce(encoded, "sum", lengths=lengths, unsafe=True)
        return sums / lengths.clamp_min(1)[:, None]

    def forward(self, case, state):
        meta, features, nodes, edges, loads = case.decision(state)
        parts = [self.pool(module, rows) for module, rows in
                 ((self.nodes, nodes), (self.edges, edges), (self.loads, loads))]
        actions = self.action(torch.cat((features, *parts), dim=-1))
        # A final pooling token has causal access to the whole menu.
        return torch.cat((self.global_(meta)[None], actions, actions.mean(0, keepdim=True)), dim=0)


class DependencyFrame:
    def __init__(self, policy, hidden):
        self.policy, self.hidden = policy, hidden

    def logits(self):
        tokens = self.policy.output_adapter(self.hidden.float())
        choices = tokens[1:-1]
        context = tokens[-1].expand(len(choices), -1)
        return self.policy.preference(torch.cat((choices, context), dim=-1)).flatten()


class DependencyPolicy(Policy):
    def __init__(self, model_dir, settings, device="cuda"):
        super().__init__(model_dir, settings, device, relations=DependencyRelations)

    def build_heads(self, d):
        self.preference = mlp(2 * d, d, 1)

    def prepare(self, scene, static):
        return DependencyFeatures(scene, static, self.device)

    def logits(self, batch):
        return [DependencyFrame(self, hidden).logits() for hidden in self.contexts(batch)]

    @torch.inference_mode()
    def choose(self, case, state, metrics):
        hidden = self.contexts([(case, state)], metrics)[0]
        metrics["head_calls"] += 1
        values = timed(metrics, "heads", lambda: DependencyFrame(self, hidden).logits(), gpu=self.gpu)
        result = values.float().tolist()
        if not all(isfinite(value) for value in result):
            raise RuntimeError("Qwen candidate head returned non-finite scores")
        return result

    def reset_memory(self):
        if self.gpu:
            torch.cuda.reset_peak_memory_stats(self.device)

    def memory(self):
        if not self.gpu:
            return {}
        return {"gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device)}
