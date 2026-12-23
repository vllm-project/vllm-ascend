# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ling weighted CSA on Ascend. Only the index keys are compressed."""

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

from vllm_ascend.attention.indexer_kpool import AscendIndexerKPoolMetadata, Glm5NextKPoolIndexerBackend
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.bailing_moe_v3 import use_ling_dspark_graph
from vllm_ascend.models.bailing_moe_v3.csa_cache import dspark_visible, store_csa
from vllm_ascend.models.bailing_moe_v3.csa_prefill import (
    _expand_groups,
    _stable_keys,
    csa_block_scores,
    ling_csa_prefill,
    prepare_prefill_query,
    round_prefill_e4m3,
)
from vllm_ascend.models.glm5next.kv_cache import (
    Glm5NextIndexerCache,
    Glm5NextTailCache,
    get_kpool_tail_ring_capacity,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.bailing_moe_v3 import LingCSAIndexer

logger = init_logger(__name__)

_MAX_DECODE_KEY_ELEMENTS = 64 * 1024 * 1024
# At most 64 MiB of FP32 dots per prefill tile, except for the one-row minimum.
_MAX_PREFILL_DOT_ELEMENTS = 16 * 1024 * 1024
_MIN_LIGHTNING_PREFILL_ROWS = 128
_FP32_EXPONENT_UNIT = 1 << 23


def pool_csa_keys(keys: torch.Tensor, gates: torch.Tensor | None, position_bias: torch.Tensor | None) -> torch.Tensor:
    """Pool each channel over a complete group before normalization and RoPE."""
    logits = torch.zeros_like(keys, dtype=torch.float32) if gates is None else gates.float()
    if position_bias is not None:
        logits = logits + position_bias.float()
    return (logits.softmax(dim=-2) * keys).sum(dim=-2).to(keys.dtype)


def csa_select_tokens(logits: torch.Tensor, visible_lengths: torch.Tensor, ratio: int, budget: int) -> torch.Tensor:
    """Expand selected causal groups in sequence order, then append the tail."""
    if ratio < 2 or budget <= 0 or budget % ratio:
        raise ValueError("CSA requires ratio > 1 and a positive budget divisible by it")
    rows, blocks = logits.shape
    k = budget // ratio
    device = logits.device
    if blocks <= k:
        tokens = torch.arange(budget + ratio - 1, device=device)
        return torch.where(tokens[None, :] < visible_lengths[:, None], tokens, -1).int()

    complete = visible_lengths.int() // ratio
    ids = torch.arange(blocks, dtype=torch.int32, device=device)[None, :]
    visible = ids < complete[:, None]
    # Only the threshold is needed. Stable ties favor earlier groups, even
    # when the device topk returns tied entries in an arbitrary order.
    scores = logits.float().masked_fill(~visible, -torch.inf)
    cutoff = scores.topk(k, sorted=False).values.amin(-1, keepdim=True)
    above = scores > cutoff
    tied = scores == cutoff
    # The reference radix order ranks +0 ahead of -0.
    positive_zero = (scores.contiguous().view(torch.int32) == 0) & tied
    need_negative_zero = (cutoff == 0) & ((above | positive_zero).sum(-1, keepdim=True, dtype=torch.int32) < k)
    above |= positive_zero & need_negative_zero
    tied &= (cutoff != 0) | (positive_zero != need_negative_zero)
    remaining = k - above.sum(-1, keepdim=True, dtype=torch.int32)
    winners = above | (tied & (tied.cumsum(-1, dtype=torch.int32) <= remaining))
    # FP32 positions are exact for the supported context sizes. Using float
    # topk here also avoids a host integer sort on accelerators.
    selected = torch.where(visible & winners, ids, blocks).float()
    selected = selected.topk(k, largest=False, sorted=True).values.int()
    members = selected[:, :, None] * ratio + torch.arange(ratio, device=device, dtype=torch.int32)
    members = members.masked_fill(selected[:, :, None] == blocks, -1).flatten(1)
    offsets = torch.arange(ratio - 1, device=device)
    tail = complete[:, None] * ratio + offsets
    tail = tail.masked_fill(tail >= visible_lengths[:, None], -1)
    # Short rows must have their tail directly after the last complete group.
    result = members.new_full((rows, budget + ratio - 1), -1)
    result[:, :budget] = members
    result.scatter_(1, complete.clamp(0, k)[:, None] * ratio + offsets, tail.int())
    return result.int()


def _select_dspark_tokens(scores, visible, ratio, budget):
    """Keep graph selection device-only, including ties at the last group."""
    rows, groups = scores.shape
    k = budget // ratio
    if scores.device.type != "npu" or get_ascend_device_type() != AscendDeviceType.A3 or (ratio, k) != (4, 512):
        return csa_select_tokens(scores, visible, ratio, budget)

    # Reuse the FP32 tie repair and packer with a causal cutoff per verification row.
    ids = torch.arange(groups, dtype=torch.int32, device=scores.device)
    scores.masked_fill_(ids[None, :] >= (visible.int() // ratio)[:, None], -torch.inf)
    top = scores.topk(k, sorted=False).values
    rank = torch.empty_like(scores)
    tile = 1024
    _stable_keys[(rows, cdiv(groups, tile))](scores, top, rank, groups, k, tile)
    selected = rank.topk(k, largest=False, sorted=False).indices.float()
    ordered = selected.topk(k, largest=False, sorted=True).values
    tokens = scores.new_empty((rows, budget + ratio - 1), dtype=torch.int32)
    _expand_groups[(rows,)](ordered, visible - 1, tokens, k, ratio)
    return tokens


def _score_dspark(q, weights, cache, metadata, attn_metadata, ratio, budget):
    """Uniform verification with one paged bank per request and no host length reads."""
    table = metadata.block_table
    requests = table.shape[0]
    width = attn_metadata.max_query_len
    rows, heads, dim = q.shape
    if rows != requests * width:
        raise ValueError("Ling DSpark indexer requires one equal-width query block per request")
    groups = cdiv(attn_metadata.indexer_max_seq_len, ratio)
    pages = cdiv(groups, cache.shape[1])
    if not pages or pages > table.shape[1]:
        raise ValueError("Ling DSpark indexer block table is too small for the captured sequence length")

    lengths = getattr(metadata, "raw_seq_lens", None)
    ends = getattr(metadata, "cum_query_lens", None)
    if (
        q.device.type == "npu"
        and get_ascend_device_type() == AscendDeviceType.A3
        and width in (1, 6)
        and 0 < requests <= 32
        and lengths is not None and lengths.is_contiguous() and lengths.numel() >= requests
        and ends is not None and ends.numel()
        and metadata.positions.is_contiguous() and metadata.positions.numel() >= rows
        and lengths.device == ends.device == metadata.positions.device == q.device
    ):
        visible = dspark_visible(metadata.positions, lengths, ends, requests, width)
    else:
        visible = (metadata.positions[:rows] + 1).view(requests, width)
        if lengths is not None:
            visible = torch.minimum(visible, lengths[:requests, None])
        visible = visible.clamp_min(0)
        if ends is not None:
            padding = torch.arange(rows, device=q.device) >= ends[-1:]
            visible = visible.masked_fill(padding.view(requests, width), 0)
    if groups <= budget // ratio:
        return csa_select_tokens(q.new_empty(rows, 0), visible.flatten(), ratio, budget)

    if (
        q.device.type == "npu"
        and get_ascend_device_type() == AscendDeviceType.A3
        and (ratio, budget, heads, dim) == (4, 2048, 32, 128)
        and width in (1, 6)
        and 0 < requests <= 32
        and groups <= 262_144
        and q.dtype == cache.dtype == torch.bfloat16
        and weights.dtype == torch.float32
        and cache.ndim == 4
        and cache.shape[1] in (32, 160)
        and cache.shape[2:] == (1, 128)
        and cache.stride(0) >= cache.shape[1] * dim
        and cache.stride(0) % 16 == 0
        and cache.stride(1) == dim
        and cache.stride(3) == 1
        and table.dtype == torch.int32
        and table.stride(1) == 1
        and hasattr(torch.ops._C_ascend, "ling_csa_decode")
    ):
        logger.info_once("Ling CSA using Ascend C paged DSpark indexer")
        return torch.ops._C_ascend.ling_csa_decode(
            q.contiguous(), weights.contiguous(), cache, table, visible.int().contiguous(), groups
        )

    # The captured table can contain stale physical IDs after the live
    # suffix. Never dereference those IDs, including on the final partial
    # 640-token page of a 1M graph. Page zero is the reserved null block.
    table = table[:, :pages]
    columns = torch.arange(pages, dtype=torch.int32, device=q.device)
    # The final row may be graph padding even when earlier rows are live.
    active = columns[None, :] * cache.shape[1] < (visible.amax(1, keepdim=True) // ratio)
    ids = torch.where(active & (table > 0) & (table < cache.shape[0]), table, 0).long()
    # Bound each of the FP32 key bank and QK products independently. Keep
    # all candidates of a single request together for exact global TopK.
    step = max(1, _MAX_DECODE_KEY_ELEMENTS // (groups * max(dim, width * heads)))
    scores = q.new_empty((rows, groups), dtype=torch.float32)
    for start in range(0, requests, step):
        stop = min(start + step, requests)
        lo, hi = start * width, stop * width
        keys = cache.index_select(0, ids[start:stop].flatten()).view(stop - start, -1, dim)
        queries = q[lo:hi].reshape(stop - start, width * heads, dim)
        dots = torch.bmm(queries.float(), keys[:, :groups].float().transpose(1, 2))
        dots = dots.view(hi - lo, heads, groups)
        scores[lo:hi] = dots.relu_().mul_(weights[lo:hi].unsqueeze(-1)).sum(1)
        del keys, dots
    return _select_dspark_tokens(scores, visible.flatten(), ratio, budget)


def _rotate(x, cos, sin, interleave):
    """Rotate the first dimensions in NeoX order, preserving the NoPE suffix."""
    half = cos.shape[-1]
    prefix = x[..., : 2 * half].float()
    if interleave:
        real, imag = prefix[..., ::2], prefix[..., 1::2]
    else:
        real, imag = prefix.chunk(2, dim=-1)
    if x.ndim == 3:
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return torch.cat((real * cos - imag * sin, imag * cos + real * sin, x[..., 2 * half :]), -1).to(x.dtype)


def _quantize(x, hadamard, *, fused_prefill=False):
    """Round to E4M3 with a UE8M0 scale per 128 values on devices without FP8.

    An E4M3 normal has three fraction bits. Subnormals have constant
    spacing 2**-9 in scaled space. Both the scale and its inverse are
    powers of two, so the dequantized result is representable in BF16.
    """
    dim = x.shape[-1]
    rotated = (torch.mm(x.reshape(-1, dim).float(), hadamard) * dim**-0.5).bfloat16()
    if fused_prefill and dim == 128 and rotated.is_contiguous():
        return round_prefill_e4m3(rotated).view_as(x)
    rotated = rotated.float()
    mag = rotated.abs()
    # Construct exact powers of two. Approximate log2/exp2 can turn a
    # tie-to-even into an upward round on A3. 448 = 1.75 * 2**8, so the
    # minimum step exponent is Emax - 8 - 9 plus one for mantissas > 1.75.
    peak = mag.amax(dim=-1, keepdim=True).clamp_min(1e-4).view(torch.int32)
    # A3 graph replay can lose the scalar shift count in bits >> 23.
    # Absolute FP32 encodings are nonnegative, so integer division is exact.
    peak_exp = torch.div(peak, _FP32_EXPONENT_UNIT, rounding_mode="trunc")
    min_exp = peak_exp - 17 + ((peak & 0x7FFFFF) > 0x600000).int()
    exp = torch.div(mag.contiguous().view(torch.int32), _FP32_EXPONENT_UNIT, rounding_mode="trunc") - 3
    # A3 left shift expands both operands to int64. The biased exponent is
    # in [96, 252] for finite BF16 inputs, so int32 multiplication is exact.
    step = (torch.maximum(exp, min_exp) * _FP32_EXPONENT_UNIT).view(torch.float32)
    return ((rotated / step).round() * step).bfloat16().view_as(x)


def _groups(raw, tail, pages, metadata, ratio):
    """Reassemble pools spanning two chunks without crossing request boundaries."""
    rows = torch.arange(raw.shape[0], device=raw.device)
    ends = metadata.cum_query_lens
    request = (rows[:, None] >= ends[None, :]).sum(1).clamp_max(ends.shape[0] - 1)
    pos = metadata.positions[: raw.shape[0]]
    offset = pos % ratio
    page = pages.index_select(0, request)
    # A ring page can have padding shared with the compressed cache.
    width = raw.shape[-1]
    # View padding as part of each page rather than densifying the entire
    # allocation. Page strides need not be a multiple of the row width.
    storage = tail.as_strided((tail.shape[0], tail.stride(0)), (tail.stride(0), 1))
    cols = torch.arange(ratio, device=raw.device)
    capacity = tail.shape[1]
    rings = storage.index_select(0, pages.clamp(0, tail.shape[0] - 1).long())[:, : capacity * width]
    lengths = metadata.raw_seq_lens.index_select(0, request)
    if capacity == ratio:
        previous = rings.index_select(0, request).reshape(-1, width)
        first_retained = lengths - lengths % ratio
        slot = offset
    else:
        # Verification writes the whole proposed block before acceptance is
        # known. Keep one pool plus lookahead so a retry can recover its
        # committed prefix, even when the ring wraps inside that pool.
        history = ((pos - offset)[:, None] + cols) % capacity + request[:, None] * capacity
        previous = rings.reshape(-1, width).index_select(0, history.flatten())
        first_retained = lengths - capacity
        slot = pos % capacity
    source = (rows - offset)[:, None] + cols
    current = raw.index_select(0, source.flatten().clamp(0, raw.shape[0] - 1))
    from_ring = source < metadata.query_start_loc.index_select(0, request)[:, None]
    groups = torch.where(from_ring.reshape(-1, 1), previous, current).view(-1, ratio, width)
    retain = (rows < ends[-1:]) & (pos >= first_retained) & (page > 0) & (page < tail.shape[0])
    return groups, torch.where(retain, page * capacity + slot, -1)


class AscendLingCSAIndexer(nn.Module):
    """Build causal logical token indices for the native sparse MLA kernel."""

    num_cache_tensors = 1
    enable_sparse_li_c8 = False

    def __init__(self, indexer: "LingCSAIndexer", prefix: str, config: VllmConfig):
        super().__init__()
        self.indexer = indexer
        self.attn_layer_name = f"{prefix}.attn"
        self.head_dim = indexer.head_dim
        self.ratio = indexer.ratio
        self.topk_tokens = indexer.budget
        self.topk_output_width = self.topk_tokens + self.ratio - 1
        parallel = config.parallel_config
        if parallel.prefill_context_parallel_size > 1 or parallel.decode_context_parallel_size > 1:
            raise NotImplementedError("Ling CSA requires context parallelism disabled")
        spec = config.speculative_config
        if spec is not None and (
            spec.method != "dspark"
            or spec.draft_model_config is None
            or "LingV3ForCausalLMDSparkMLA" not in (spec.draft_model_config.architectures or ())
            or (not config.model_config.enforce_eager and not use_ling_dspark_graph(config))
        ):
            raise NotImplementedError(
                "Ling CSA requires Ling V3 MLA DSpark with --enforce-eager or the K=5 decode graph"
            )
        if (
            self.head_dim != 128
            or self.ratio != 4
            or indexer.rope_dim != 64
            or any(
                getattr(indexer.config, field, 128) != 128
                for field in ("index_quant_group_size", "ling_csa_index_quant_group_size")
            )
        ):
            raise NotImplementedError(
                "Ling CSA requires 128-wide index heads and scales, 64 rotary dimensions and ratio 4"
            )
        self.k_cache = Glm5NextIndexerCache(
            head_dim=self.head_dim,
            dtype=torch.bfloat16,
            cache_role="indexer",
            prefix=f"{prefix}.indexer.k_cache",
            cache_config=config.cache_config,
            compress_ratio=self.ratio,
        )
        # Store unpooled keys, channel gates and the anchor's rotary factors.
        self.tail_cache = Glm5NextTailCache(
            head_dim=self.head_dim + indexer.rope_dim // 2,
            dtype=torch.float32,
            prefix=f"{prefix}.indexer.tail_cache",
            compress_ratio=self.ratio,
            ring_capacity=get_kpool_tail_ring_capacity(config, self.ratio),
        )
        self.register_buffer("hadamard", None, persistent=False)

    @property
    def wq_b(self):
        return self.indexer.wq_b

    def process_weights_after_loading(self):
        h = torch.ones(1, 1, device="cpu", dtype=torch.float32)
        while h.shape[0] < self.head_dim:
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        self.hadamard = h.to(self.indexer.wk_gate_ape.device)
        logger.info_once(
            "Ling CSA: weighted pooling ratio=%d, token budget=%d, E4M3 index scores, native SFA",
            self.ratio,
            self.topk_tokens,
        )

    def get_topk_lengths(self, positions):
        visible = (positions + 1).clamp_min(0)
        return (visible // self.ratio * self.ratio).clamp_max(self.topk_tokens) + visible % self.ratio

    def _score(self, q, weights, cache, metadata, attn_metadata, li_lengths=None):
        if getattr(attn_metadata, "dspark_graph", False):
            return _score_dspark(q, weights, cache, metadata, attn_metadata, self.ratio, self.topk_tokens)
        table = metadata.block_table
        page_size = cache.shape[1]
        if attn_metadata.max_query_len == 1 and table.shape[0] == q.shape[0]:
            visible = metadata.positions[: q.shape[0]] + 1
            # Uniform decode: all dimensions and addresses must be graph-stable.
            columns = torch.arange(table.shape[1], device=q.device)
            ids = torch.where(columns[None, :] * page_size < (visible // self.ratio)[:, None], table, 0)
            # At 1M, a single gathered FP32 key bank is 128 MiB. Tile
            # across requests, never across the candidates of a top-k.
            step = max(1, _MAX_DECODE_KEY_ELEMENTS // (table.shape[1] * page_size * self.head_dim))
            result = []
            for start in range(0, q.shape[0], step):
                stop = min(start + step, q.shape[0])
                safe_ids = ids[start:stop].flatten().clamp(0, cache.shape[0] - 1).long()
                keys = cache.index_select(0, safe_ids).view(stop - start, -1, self.head_dim)
                dots = torch.bmm(q[start:stop].float(), keys.float().transpose(1, 2))
                scores = dots.relu_().mul_(weights[start:stop].unsqueeze(-1)).sum(1)
                result.append(csa_select_tokens(scores, visible[start:stop], self.ratio, self.topk_tokens))
            return result[0] if len(result) == 1 else torch.cat(result)

        # Mixed prefill: one key bank per request, with bounded score scratch.
        starts = attn_metadata.query_start_loc_cpu[: table.shape[0] + 1].tolist()
        pages = table.shape[1]
        if attn_metadata.indexer_max_seq_len:
            span = self.ratio * page_size
            required_pages = (attn_metadata.indexer_max_seq_len + span - 1) // span
            pages = min(pages, required_pages)
        if pages * page_size <= self.topk_tokens // self.ratio:
            visible = metadata.positions[: q.shape[0]] + 1
            return csa_select_tokens(q.new_empty(q.shape[0], 0), visible, self.ratio, self.topk_tokens)
        # LightningIndexerV2 and its exact repair consume a contiguous causal
        # suffix. An eager batch can supply one such slice per request.
        use_lightning = (
            q.device.type == "npu"
            and get_ascend_device_type() == AscendDeviceType.A3
            and len(starts) == table.shape[0] + 1
            and starts[0] == 0
            and starts[-1] == q.shape[0]
            and metadata.num_actual_tokens == q.shape[0]
            and metadata.query_start_loc is not None
            and metadata.pool_tail is not None
            and metadata.raw_seq_lens is not None
            and q.shape[0] >= _MIN_LIGHTNING_PREFILL_ROWS
            and q.shape[1:] == (32, 128)
            and q.dtype == cache.dtype == torch.bfloat16
            and cache.ndim == 4
            and page_size in (32, 160)
            and cache.shape[2:] == (1, 128)
            and self.topk_tokens == 2048
            and self.ratio == 4
            and hasattr(torch.ops._C_ascend, "npu_lightning_indexer_v2_metadata")
            and hasattr(torch.ops._C_ascend, "npu_lightning_indexer_v2")
        )
        if use_lightning and table.shape[0] == 1:
            selected, _ = ling_csa_prefill(
                q,
                weights,
                cache,
                metadata,
                pages,
                _MAX_PREFILL_DOT_ELEMENTS,
                grouped=getattr(attn_metadata, "grouped_prefill", False),
                li_lengths=li_lengths,
            )
            return selected
        visible = metadata.positions[: q.shape[0]] + 1
        output = torch.full((q.shape[0], self.topk_output_width), -1, dtype=torch.int32, device=q.device)
        tile = max(1, min(128, _MAX_PREFILL_DOT_ELEMENTS // (self.indexer.n_heads * page_size * pages)))
        for req, (begin, end) in enumerate(zip(starts, starts[1:])):
            if end <= begin or begin < 0:
                continue
            if use_lightning and end - begin >= _MIN_LIGHTNING_PREFILL_ROWS:
                request = slice(req, req + 1)
                query = slice(begin, end)
                request_metadata = replace(
                    metadata,
                    block_table=table[request],
                    seq_lens=metadata.seq_lens[request],
                    positions=metadata.positions[query],
                    raw_seq_lens=metadata.raw_seq_lens[request],
                    num_actual_tokens=end - begin,
                    query_start_loc=metadata.query_start_loc[req : req + 2] - begin,
                    pool_tail=metadata.pool_tail[request],
                )
                # Repair must keep the fallback's batch-wide page bound and
                # tile shape. Mixed attention still expects full token IDs.
                output[query], _ = ling_csa_prefill(
                    q[query], weights[query], cache, request_metadata, pages, _MAX_PREFILL_DOT_ELEMENTS
                )
                continue
            ids = table[req, :pages].long().clamp(0, cache.shape[0] - 1)
            # The same keys are read by all query tiles of this request.
            keys = cache.index_select(0, ids).view(-1, self.head_dim).float()
            for lo in range(begin, end, tile):
                hi = min(lo + tile, end)
                scores = csa_block_scores(q[lo:hi], keys, weights[lo:hi])
                output[lo:hi] = csa_select_tokens(scores, visible[lo:hi], self.ratio, self.topk_tokens)
        return output

    def forward(
        self,
        hidden_states,
        q_c,
        k_hidden_states,
        indexer_metadata: AscendIndexerKPoolMetadata,
        compute_topk=True,
        attn_q_gather_handle=None,
    ):
        m = indexer_metadata
        if isinstance(q_c, tuple) or attn_q_gather_handle is not None:
            raise NotImplementedError("Ling CSA expects unquantized, replicated index queries")
        layer = self.indexer
        cache = Glm5NextKPoolIndexerBackend._bound_cache(self.k_cache)
        tail = Glm5NextKPoolIndexerBackend._bound_cache(self.tail_cache)
        # The pooled cache uses absolute positions. Only the MLA layer owns M-RoPE.
        layers = get_forward_context().attn_metadata
        tail_meta = layers[self.tail_cache.prefix]
        attn_metadata = layers[self.attn_layer_name]
        n = hidden_states.shape[0]
        half = layer.rope_dim // 2
        cos = attn_metadata.indexer_cos[:n].reshape(n, -1)[:, :half].float()
        sin = attn_metadata.indexer_sin[:n].reshape(n, -1)[:, :half].float()
        k = layer.wk(k_hidden_states[:n])[0]
        gate = layer.wk_gate(k_hidden_states[:n])[0]
        raw = torch.cat((k.float(), gate.float(), cos, sin), -1)
        groups, tail_rows = _groups(raw, tail, tail_meta.block_table[:, 0].long(), m, self.ratio)
        keys, gates, anchor_cos, anchor_sin = groups.split((self.head_dim, self.head_dim, half, half), -1)
        pooled = pool_csa_keys(keys.bfloat16(), gates, layer.wk_gate_ape)
        normalized = layer.k_norm(pooled)
        rotated = _rotate(normalized, anchor_cos[:, 0], anchor_sin[:, 0], layer.interleave)
        slots = m.slot_mapping[:n]
        slots = slots.masked_fill((slots < cache.shape[1]) | (slots >= cache.shape[0] * cache.shape[1]), -1)
        fused_prefill = getattr(attn_metadata, "grouped_prefill", False)
        quantized = _quantize(rotated, self.hadamard, fused_prefill=fused_prefill)
        store_csa(quantized, raw, slots, tail_rows, cache, tail)
        if not compute_topk:
            return None
        # In eager prefill all complete groups can fit the budget. Still
        # cache the pooled keys above for later chunks and decode.
        if attn_metadata.max_query_len > 1 and 0 < attn_metadata.indexer_max_seq_len <= self.topk_output_width:
            selected = csa_select_tokens(k.new_empty(n, 0), m.positions[:n] + 1, self.ratio, self.topk_tokens)
        else:
            query = layer.wq_b(q_c[:n])[0].view(n, layer.n_heads, self.head_dim)
            gates = layer.weights_proj(hidden_states)[0]
            li_lengths = None
            if (
                fused_prefill
                and query.shape == (n, 32, 128)
                and query.dtype == torch.bfloat16
                and query.is_contiguous()
                and gates.shape == (n, 32)
                and gates.is_contiguous()
                and cos.shape == sin.shape == (n, 32)
                and cos.stride(1) == sin.stride(1) == 1
                and m.seq_lens is not None
                and m.seq_lens.numel() == 1
                and m.pool_tail is not None
                and m.pool_tail.numel() == 1
            ):
                q, weights, li_lengths = prepare_prefill_query(
                    query, cos, sin, layer.interleave, gates, self.hadamard, m
                )
            else:
                q = _quantize(_rotate(query, cos, sin, layer.interleave), self.hadamard, fused_prefill=fused_prefill)
                weights = gates.float() * layer.n_heads**-0.5 * self.head_dim**-0.5
            selected = self._score(q, weights, cache, m, attn_metadata, li_lengths)
            if attn_metadata.dspark_graph:
                # Zero-length padded rows are already emitted as all -1.
                return selected.unsqueeze(1).contiguous()
            # Only single-request, unpadded prefills emit compact group IDs.
            if fused_prefill and selected.shape[-1] == self.topk_tokens // self.ratio + 1:
                return selected.unsqueeze(1)
        padding = torch.arange(n, device=k.device) >= m.cum_query_lens[-1:]
        return selected.masked_fill(padding[:, None], -1).unsqueeze(1).contiguous()
