# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import divide, get_tp_group, tensor_model_parallel_all_reduce
from vllm.ir.ops import rms_norm

from .sconv import kv_conv


def clip_norm(x, threshold, scale=1):
    v = x.float() * scale
    norm = v.square().sum(-1, keepdim=True).sqrt()
    return (v * (threshold / (norm + 1e-6)).clamp(max=1)).to(x.dtype)


def shard_attention_weight(name, tensor, rank, world_size):
    if name == "attn.rel_logits_proj.proj":
        return tensor
    axis = 1 if name == "attn.wo_ud.weight" or name.endswith(".static_w") else 0
    width = divide(tensor.size(axis), world_size)
    return tensor.narrow(axis, rank * width, width).contiguous()


class AscendInkling2Attention(nn.Module):
    def __init__(self, cfg, is_local):
        super().__init__()
        self.cfg = cfg
        self.is_local = is_local
        prefix = "swa_" if is_local else ""
        tp_size = get_tp_group().world_size
        self.num_heads = divide(cfg[prefix + "num_attention_heads"], tp_size)
        self.num_kv_heads = divide(cfg[prefix + "num_key_value_heads"], tp_size)
        self.cache_layers = nn.ModuleList()

    def forward(self, inputs, w, cache, offset):
        cfg, local = self.cfg, self.is_local
        xq, xk, xv = inputs
        prefix = "swa_" if local else ""
        heads, kv_heads = self.num_heads, self.num_kv_heads
        dim = cfg[prefix + "head_dim"]

        def project(x, name):
            return F.linear(x, w["attn." + name + ".weight"])

        q = clip_norm(
            project(xq, "wq_du").reshape(-1, heads, dim), cfg["qk_l2_clip_threshold"], w["attn.q_l2_clip.scale"].float()
        )
        k = kv_conv(project(xk, "wk_dv"), xk, w, "attn.k_sconv", dim, cache)
        k = clip_norm(k.reshape(-1, kv_heads, dim), cfg["qk_l2_clip_threshold"])
        v = kv_conv(project(xv, "wv_dv"), xv, w, "attn.v_sconv", dim, cache)
        v = rms_norm(v.float().reshape(-1, kv_heads, dim), None, cfg["rms_norm_eps"]).bfloat16()
        r = clip_norm(
            project(xq, "wr_du").reshape(-1, heads, cfg["d_rel"]),
            cfg["rel_l2_clip_threshold"],
            w["attn.rel_l2_clip.scale"].float(),
        )
        cache.write_kv(k, v)
        if "key" in cache:
            k = torch.cat((cache["key"], k))
            v = torch.cat((cache["value"], v))
        end = offset + len(xq)
        pos = torch.arange(offset, end, device=xq.device)
        delta = pos[:, None] - torch.arange(end - len(k), end, device=xq.device)
        if not local:
            tau = 1 + cfg["log_scaling_alpha"] * ((pos.float() + 1) / cfg["log_scaling_n_floor"]).clamp_min(1).log()
            q = (q.float() * tau[:, None, None]).bfloat16()
            r = (r.float() * tau[:, None, None]).bfloat16()
        table = (r.float() @ w["attn.rel_logits_proj.proj"].float()).bfloat16().float()
        bias = table.transpose(0, 1).gather(-1, delta.clamp(0, table.shape[-1] - 1).expand(heads, -1, -1))
        bias = bias.masked_fill(delta >= table.shape[-1], 0)
        scores = (
            q.float().transpose(0, 1) @ k.float().repeat_interleave(heads // kv_heads, 1).permute(1, 2, 0)
        ) / math.sqrt(dim) + bias
        if local:
            scores = scores.masked_fill(delta >= cfg["sliding_window_size"], -torch.inf)
        scores = scores.masked_fill(delta < 0, -torch.inf)
        sink = project(xq, "attn_sink_proj").float().T.unsqueeze(-1)
        probs = torch.cat((scores, sink), -1).softmax(-1)[:, :, :-1]
        attended = (probs @ v.float().repeat_interleave(heads // kv_heads, 1).transpose(0, 1)).transpose(0, 1)
        gated = attended.reshape(len(xq), -1) * project(xq, "gate_attn").float().sigmoid()
        return tensor_model_parallel_all_reduce(project(gated.bfloat16(), "wo_ud"))
