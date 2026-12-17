# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import divide, get_tp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context
from vllm.ir.ops import rms_norm

from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.compilation.updatable_graph import get_capture_resource, register_task

from .sconv import GraphVisitCache, PagedVisitCache, kv_conv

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


@dataclass(frozen=True, slots=True)
class InklingFIAParams:
    layer_name: str
    rows: int

    def resolve(self, metadata):
        lengths = metadata[self.layer_name].seq_lens_list[: self.rows]
        return {"actual_seq_kvlen": lengths + [0] * (self.rows - len(lengths))}


def _paged_fia(q, relative, sink, kc, vc, positions, blocks, lengths, window, mask, graph_layer=None):
    """Paged BNSD decode with Inkling's relative scores and query-dependent sink."""
    page_size = kc.shape[1]
    delta = positions[:, None, None] - torch.arange(blocks.shape[1] * page_size, device=q.device)
    bias_range = relative.shape[-1]
    index = delta.clamp(0, bias_range - 1).expand(-1, q.shape[1], -1)
    bias = relative.gather(-1, index).masked_fill((delta < 0) | (delta >= bias_range), 0)
    params = dict(
        query=q.unsqueeze(2),
        key=kc.flatten(2),
        value=vc.flatten(2),
        pse_shift=bias.unsqueeze(2),
        block_table=blocks,
        block_size=page_size,
        input_layout="BNSD",
        actual_seq_qlen=[1] * len(q),
        actual_seq_kvlen=lengths,
        num_query_heads=q.shape[1],
        num_key_value_heads=kc.shape[2],
        softmax_scale=q.shape[-1] ** -0.5,
        atten_mask=mask if window else None,
        sparse_mode=4 if window else 0,
        pre_tokens=window - 1 if window else 2147483647,
        next_tokens=0,
        return_softmax_lse=True,
    )
    if graph_layer is None:
        result, lse = torch_npu.npu_fused_infer_attention_score_v2(**params)
    else:
        result = torch.empty_like(params["query"])
        lse = torch.empty((*result.shape[:-1], 1), dtype=torch.float32, device=q.device)
        workspace = get_capture_resource(
            ("inkling_fia", q.shape, kc.shape, blocks.shape, window),
            lambda: torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(**params),
        )
        register_task(
            torch_npu.npu_fused_infer_attention_score_v2.out,
            dict(params, workspace=workspace, out=[result, lse]),
            InklingFIAParams(graph_layer, len(q)),
        )
    # The sink adds a softmax term with zero value. Restore it using the
    # log-sum-exp over the real keys, before applying the query's output gate.
    return result.squeeze(2).float() * (lse.reshape_as(sink) - sink).sigmoid().unsqueeze(-1)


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
        pos = (
            cache.positions
            if isinstance(cache, (GraphVisitCache, PagedVisitCache))
            else torch.arange(offset, offset + len(xq), device=xq.device)
        )
        if not local:
            tau = 1 + cfg["log_scaling_alpha"] * ((pos.float() + 1) / cfg["log_scaling_n_floor"]).clamp_min(1).log()
            q = (q.float() * tau[:, None, None]).bfloat16()
            r = (r.float() * tau[:, None, None]).bfloat16()
        projection = w["attn.rel_logits_proj.proj"]
        sink = project(xq, "attn_sink_proj")
        if isinstance(cache, PagedVisitCache):
            attended = torch.empty_like(q, dtype=torch.float32)
            self._paged_into(cache, q, k, v, r, projection, sink, attended)
        elif isinstance(cache, GraphVisitCache):
            attended = torch.empty_like(q, dtype=torch.float32)
            self._attend_batch(cache, q, k, v, r, projection, sink, attended)
        else:
            attended = self._attend_cached(cache, q, k, v, r, projection, sink, offset)
        gated = attended.reshape(len(xq), -1) * project(xq, "gate_attn").float().sigmoid()
        return tensor_model_parallel_all_reduce(project(gated.bfloat16(), "wo_ud"))

    @eager_break_during_capture
    def _paged_into(self, cache, q, k, v, r, projection, sink, out):
        from vllm_ascend.device.device_op import DeviceOperator

        owner = cache.owner
        md = get_forward_context().attn_metadata[owner.layer_name]
        kc, vc = owner.kv_cache
        if owner.impl.use_bnsd_kv_cache:
            kc, vc = kc.transpose(1, 2), vc.transpose(1, 2)
        count = len(q) if cache.full_decode else md.num_actual_tokens
        if count:
            DeviceOperator.reshape_and_cache(
                k[:count],
                v[:count],
                *owner.kv_cache,
                md.slot_mapping[:count],
                use_bnsd=owner.impl.use_bnsd_kv_cache,
            )
        window = owner.sliding_window or 0
        if cache.full_decode or (count and md.attn_state == AscendAttentionState.DecodeOnly and md.max_query_len == 1):
            layer_name = owner.layer_name if cache.full_decode else None
            lengths = md.seq_lens_list[:count]
            blocks = md.block_tables[:count]
            if cache.full_decode:
                lengths = lengths + [0] * (count - len(lengths))
            else:
                pages = math.ceil(max(lengths) / kc.shape[1])
                blocks = blocks[:, :pages].contiguous()
            relative = (r[:count].float() @ projection.float()).bfloat16()
            result = _paged_fia(
                q[:count],
                relative,
                sink[:count],
                kc,
                vc,
                cache.positions[:count],
                blocks,
                lengths,
                window,
                md.attn_mask,
                layer_name,
            )
            if cache.full_decode:
                result.masked_fill_(md.slot_mapping[:count, None, None] < 0, 0)
            out[:count].copy_(result)
            out[count:].zero_()
            return

        # Tiled prefill reads only the prefix. Current rows may have no
        # physical slot when the scheduler already evicted their window.
        start = 0
        for req, stop in enumerate(md.actual_seq_lengths_q):
            stop = min(stop, md.num_actual_tokens)
            if stop <= start:
                continue
            offset = md.seq_lens_list[req] - (stop - start)
            first = max(0, offset - window + 1) if window else 0
            rows = slice(start, stop)
            keys, values = k[rows], v[rows]
            if first < offset:
                pos = torch.arange(first, offset, device=q.device)
                pages = md.block_tables[req, pos // kc.shape[1]]
                cols = pos % kc.shape[1]
                keys = torch.cat((kc[pages, cols], keys))
                values = torch.cat((vc[pages, cols], values))
            attended = self._attend(q[rows], keys, values, r[rows], projection, sink[rows], offset)
            out[rows].copy_(attended)
            start = stop
        out[start:].zero_()

    @eager_break_during_capture
    def _attend_batch(self, batch, q, k, v, r, projection, sink, out):
        out.zero_()
        for rows, offset, cache in batch.caches:
            out[rows].copy_(
                self._attend_cached(cache, q[rows], k[rows], v[rows], r[rows], projection, sink[rows], offset)
            )

    def _attend_cached(self, cache, q, k, v, r, projection, sink, offset):
        cache.write_kv(k, v)
        if "key" in cache:
            k = torch.cat((cache["key"], k))
            v = torch.cat((cache["value"], v))
        return self._attend(q, k, v, r, projection, sink, offset)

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
