# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import torch
import torch.nn.functional as F
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import divide, get_tp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.ir.ops import rms_norm

from vllm_ascend.device.device_config import is_950

from .sconv import kv_conv

_MAX_SCORE_ELEMENTS = 32 * 1024 * 1024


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

    def forward(self, inputs, w, cache, tau):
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
        k = kv_conv(project(xk, "wk_dv"), xk, w, "attn.k_sconv", cache)
        k = clip_norm(k.reshape(-1, kv_heads, dim), cfg["qk_l2_clip_threshold"])
        v = kv_conv(project(xv, "wv_dv"), xv, w, "attn.v_sconv", cache)
        v = rms_norm(v.float().reshape(-1, kv_heads, dim), None, cfg["rms_norm_eps"]).bfloat16()
        r = clip_norm(
            project(xq, "wr_du").reshape(-1, heads, cfg["d_rel"]),
            cfg["rel_l2_clip_threshold"],
            w["attn.rel_l2_clip.scale"].float(),
        )
        if not local:
            q = (q.float() * tau[:, None, None]).bfloat16()
            r = (r.float() * tau[:, None, None]).bfloat16()
        projection = w["attn.rel_logits_proj.proj"]
        sink = project(xq, "attn_sink_proj")
        attended = torch.empty_like(q, dtype=torch.float32)
        self._attend_batch(cache.owner, q, k, v, r, projection, sink, attended)
        gated = attended.reshape(len(xq), -1) * project(xq, "gate_attn").float().sigmoid()
        return tensor_model_parallel_all_reduce(project(gated.bfloat16(), "wo_ud"))

    @eager_break_during_capture
    def _attend_batch(self, owner, q, k, v, r, projection, sink, out):
        ctx = get_forward_context()
        batch = ctx.additional_kwargs["inkling2_batch"]
        if batch is None:
            out.copy_(self._attend(q, k, v, r, projection, sink, 0))
            return

        md = ctx.attn_metadata[owner.layer_name]
        kc, vc = owner.kv_cache
        head_major = owner.impl.use_bnsd_kv_cache
        if head_major:
            kc, vc = kc.transpose(1, 2), vc.transpose(1, 2)
        # A request can hit a prefix page another request fills in this step.
        count = md.num_actual_tokens
        if count and k.device.type == "npu" and k.dtype == torch.bfloat16 and is_950():
            from vllm_ascend.device.device_op import DeviceOperator

            reshape_and_cache = DeviceOperator.reshape_and_cache
            reshape_and_cache(
                k[:count], v[:count], *owner.kv_cache, md.slot_mapping[:count], use_bnsd=head_major
            )  # type: ignore[call-arg, misc]
        else:
            active, blocks, cols = batch.write_indices(md.slot_mapping, kc.shape[1])
            kc[blocks, cols] = k[active]
            vc[blocks, cols] = v[active]

        out[count:].zero_()
        window = owner.sliding_window
        for rows, offset, read_indices in batch.requests:
            first = max(0, offset - window + 1) if window is not None else 0
            keys, values = k[rows], v[rows]
            if first < offset:
                blocks, cols = read_indices(md.block_tables, kc.shape[1], first)
                keys = torch.cat((kc[blocks, cols], keys))
                values = torch.cat((vc[blocks, cols], values))
            out[rows].copy_(self._attend(q[rows], keys, values, r[rows], projection, sink[rows], offset))
            del keys, values

    def _attend(self, q, k, v, r, projection, sink, offset):
        tokens, heads, dim = q.shape
        kv_heads = k.shape[1]
        window = self.cfg["sliding_window_size"] if self.is_local else None
        first_key = offset + tokens - len(k)
        tile_size = max(1, _MAX_SCORE_ELEMENTS // (heads * max(len(k), projection.shape[-1])))
        keys = k.float().permute(1, 2, 0)
        values = v.float().transpose(0, 1)
        projection = projection.float()
        output = torch.empty_like(q, dtype=torch.float32)
        for start in range(0, tokens, tile_size):
            stop = min(start + tile_size, tokens)
            left = max(first_key, offset + start - window + 1) if window else first_key
            right = offset + stop
            span = slice(left - first_key, right - first_key)
            positions = torch.arange(offset + start, right, device=q.device)
            delta = positions[:, None] - torch.arange(left, right, device=q.device)
            table = (r[start:stop].float() @ projection).bfloat16().float()
            indices = delta.clamp(0, table.shape[-1] - 1).expand(heads, -1, -1)
            bias = table.transpose(0, 1).gather(-1, indices).masked_fill_(delta >= table.shape[-1], 0)
            queries = q[start:stop].float().transpose(0, 1).reshape(kv_heads, -1, dim)
            scores = (queries @ keys[:, :, span]).view(heads, stop - start, -1)
            scores.div_(math.sqrt(dim)).add_(bias)
            if window:
                scores.masked_fill_(delta >= window, -torch.inf)
            scores.masked_fill_(delta < 0, -torch.inf)
            sinks = sink[start:stop].float().T.unsqueeze(-1)
            probs = torch.cat((scores, sinks), -1).softmax(-1)[:, :, :-1]
            result = probs.reshape(kv_heads, -1, right - left) @ values[:, span]
            output[start:stop] = result.view(heads, stop - start, dim).transpose(0, 1)
        return output

