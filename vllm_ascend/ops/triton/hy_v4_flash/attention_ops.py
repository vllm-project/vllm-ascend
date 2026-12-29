# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash attention ops."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, TypeGuard

import torch
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.ops.triton.hy_v4_flash import c8_sparse_attention as c8_ops
from vllm_ascend.ops.triton.hy_v4_flash import encode_indexpool_fp8 as encode_indexpool_fp8_ops
from vllm_ascend.ops.triton.hy_v4_flash import indexpool_cache as indexpool_cache_ops
from vllm_ascend.ops.triton.hy_v4_flash import write_c8_rows as write_c8_rows_ops
from vllm_ascend.ops.triton.hy_v4_flash.c8_layout import PackedC8KV, dequantize_c8_rows
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

if TYPE_CHECKING:
    from vllm_ascend.models.hy_v4_flash.attention_backend import FlashAttentionMetadata
# Backend implementations are selected once and consumed through this namespace.
from vllm_ascend.ops.triton.hy_v4_flash import gate_dynamic_mx_quant as mx_quant_ops
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import _SELECTION_BUDGET, _SELECTION_RATIO, ACL_FORMAT_ND
from vllm_ascend.ops.triton.hy_v4_flash.build_indexpool_candidates import expand_decode_candidates
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import (
    attend_compact_c8 as attend_compact_c8,
)
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import (
    c8_sparse_attention as c8_sparse_attention,
)
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import read_c8_banded
from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import (
    window_c8_selection as window_c8_selection,
)
from vllm_ascend.ops.triton.hy_v4_flash.pack_attention_projections import (
    pack_attention_projections as pack_attention_projections,
)
from vllm_ascend.ops.triton.hy_v4_flash.select_indexpool import _indexpool_selection_geometry

gate_dynamic_mx_quant = mx_quant_ops.gate_dynamic_mx_quant

gather_c8_qk = c8_ops.gather_c8_qk

gather_c8_rows = c8_ops.gather_c8_rows

write_c8_rows = write_c8_rows_ops.write_c8_rows

copy_pool_keys = indexpool_cache_ops.copy_pool_keys

encode_indexpool_fp8 = encode_indexpool_fp8_ops.encode_indexpool_fp8

C8_PREFILL_MAX_HEADS = 16

TRANSPOSE_BMM_MAX_TOKENS = 65536


def is_prefill_batch(batch: FlashAttentionMetadata | None) -> TypeGuard[FlashAttentionMetadata]:
    """Pure prefill requires a known flag for every request in this batch."""
    return batch is not None and bool(batch.prefill_reqs) and all(batch.prefill_reqs)


def is_decode_batch(batch: FlashAttentionMetadata | None) -> TypeGuard[FlashAttentionMetadata]:
    return batch is not None and bool(batch.prefill_reqs) and not any(batch.prefill_reqs)


def native_rms_norm(value, norm):
    """Retain nn.RMSNorm's FP32 arithmetic and final output cast."""
    if value.device.type != "npu" or not is_950():
        return norm(value)
    dtype = value.dtype
    # torch.rms_norm uses the accumulation dtype for its implicit epsilon.
    # BF16/FP16 inputs accumulate in FP32 in this PyTorch runtime.
    eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
    gamma = getattr(norm, "_hy4_decode_fp32_weight", None)
    if gamma is None:
        gamma = norm.weight.detach().float()
        norm._hy4_decode_fp32_weight = gamma
    return torch_npu.npu_rms_norm(value, gamma, eps)[0].to(dtype)


def mla_context(query, selected, kv, sink, scale, *, scores=None, query_fp32=None):
    """Tensor-only FP32 fallback preserving packed-row masks and the sink."""

    invalid_mask = None
    if isinstance(kv, PackedC8KV):
        values, invalid_mask = kv
        if scores is not None:
            order = torch.argsort((selected < 0).to(torch.int32), dim=-1, stable=True)
            scores = scores.gather(-1, order[:, None].expand(-1, scores.shape[1], -1))
    elif isinstance(kv, tuple):
        nope, rope, mask = kv
        values = torch.cat((nope[:, :, 0].float(), rope[:, :, 0].float()), dim=-1)
        invalid_mask = mask
    else:
        values = kv
    values = values.float()
    attention_query = query if query_fp32 is None else query_fp32
    if scores is None:
        scores = torch.bmm(attention_query.float(), values.transpose(1, 2))
    invalid = selected < 0 if invalid_mask is None else invalid_mask.reshape_as(selected)
    logits = (scores * scale).masked_fill(invalid[:, None], -torch.inf)
    logits = torch.cat((logits, sink[None, :, None].expand(query.shape[0], -1, 1)), -1)
    probabilities = logits.softmax(-1)[..., :-1]
    return torch.bmm(probabilities, values[..., :512]).to(query.dtype)


def native_indexpool_rope(nope, even, odd, cos, sin, dtype, *, fuse_layout=True):
    """Map HY4's even/odd input to CANN half layout and retain its output order."""
    layout = None
    if fuse_layout:
        from vllm_ascend.ops.triton.hy_v4_flash.indexpool_rope import pack_rope_inputs

        layout = pack_rope_inputs(even, odd, cos, sin)
    if layout is None:
        packed = torch.cat((even, odd), -1)
        rows = packed.shape[0]
        width = packed.shape[-1]
        packed_cos = torch.cat((cos, cos), -1).reshape(rows, 1, 1, width)
        packed_sin = torch.cat((sin, sin), -1).reshape(rows, 1, 1, width)
    else:
        packed, packed_cos, packed_sin = layout
        rows, width = packed.shape[0], packed.shape[-1]
    heads = packed.shape[1] if packed.ndim == 3 else 1
    rotated = torch_npu.npu_rotary_mul(
        packed.reshape(rows, 1, heads, width),
        packed_cos,
        packed_sin,
        rotary_mode="half",
    ).reshape_as(packed)
    if fuse_layout and torch.npu.is_current_stream_capturing():
        from vllm_ascend.ops.triton.hy_v4_flash.indexpool_rope import pack_indexpool_rope_output

        return pack_indexpool_rope_output(nope, rotated)
    return torch.cat((nope, rotated.to(dtype)), -1)


def prepare_indexpool_selection(visible, query_rows, pool_rows, *, paged=False):
    """Prepare layer-independent selection metadata once per request/forward."""
    import cann_ops_transformer  # noqa: F401 - registers the CANN 9.3 operators

    ratio, budget = _SELECTION_RATIO, _SELECTION_BUDGET
    used, residual, cutoff, offsets = _indexpool_selection_geometry(visible)
    metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
        16,
        1,
        128,
        budget,
        seqused_k=used,
        cmp_residual_k=residual,
        batch_size=1,
        max_seqlen_q=query_rows,
        max_seqlen_k=pool_rows,
        layout_q="BSND",
        layout_k="PA_BBND" if paged else "BSND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return used, residual, metadata, cutoff, offsets


def native_indexpool_select(
    query, weights, pool, visible, selection_state=None, *, fuse_postprocess=False, block_table=None, max_groups=None
):
    """Score layer-specific keys using the shared selection geometry."""
    ratio, budget = 4, 511
    paged = block_table is not None
    if paged and (
        pool.dtype != torch.bfloat16
        or pool.ndim != 4
        or pool.shape[-2:] != (1, 128)
        or not pool.is_contiguous()
        or query.shape != (6, 16, 128)
        or block_table.ndim not in (1, 2)
        or (block_table.ndim == 2 and block_table.shape[0] != 1)
        or block_table.dtype not in (torch.int32, torch.int64)
        or max_groups is None
        or max_groups <= 0
    ):
        raise ValueError("Paged BF16 IndexPool requires dense BF16 pages, six 16-head queries and one logical table")
    if selection_state is None:
        selection_state = prepare_indexpool_selection(
            visible, query.shape[0], max_groups if paged else pool.shape[0], paged=paged
        )
    used, residual, metadata, cutoff, offsets = selection_state
    # Keep B1 length/residual preparation, arithmetic and candidate expansion
    # identical; paged keys remove only the full-history materialization.
    key = pool if paged else pool.to(torch.bfloat16).view(1, -1, 1, 128)
    page_options = {"block_table": block_table.reshape(1, -1).contiguous()} if paged else {}
    groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query.to(torch.bfloat16).unsqueeze(0),
        key,
        weights.unsqueeze(0),
        budget,
        seqused_k=used,
        cmp_residual_k=residual,
        metadata=metadata,
        max_seqlen_q=query.shape[0],
        layout_q="BSND",
        layout_k="PA_BBND" if paged else "BSND",
        mask_mode=3,
        cmp_ratio=ratio,
        return_value=0,
        **page_options,
    )
    groups = groups.reshape(query.shape[0], budget)
    if fuse_postprocess:
        # Expansion casts each selected group to INT64 before arithmetic.
        # Keep the smaller native integer tensor through the value-only sort.
        return expand_decode_candidates(groups.sort(-1).values, visible)
    groups = groups.long().sort(-1).values
    history = (
        (groups[..., None] * ratio + offsets)
        .masked_fill(((groups < 0) | (groups >= cutoff[:, None]))[..., None], -1)
        .flatten(1)
    )
    tail = cutoff[:, None] * ratio + offsets
    return torch.cat((history, tail.masked_fill(tail > visible[:, None], -1)), -1)


def reuse_prefill_metadata(device, key, create):
    if device.type != "npu" or not is_forward_context_available():
        return create()
    context = get_forward_context()
    if context.cudagraph_runtime_mode is not CUDAGraphMode.NONE:
        return create()
    stream = torch.npu.current_stream(device).npu_stream
    cache = context.additional_kwargs.setdefault("hy4_prefill_metadata", {})
    key = (device, stream, *key)
    if key not in cache:
        cache[key] = create()
    return cache[key]


def logical_positions(first, end, device):
    return reuse_prefill_metadata(
        device, ("logical_positions", first, end), lambda: torch.arange(first, end, device=device)
    )


def window_candidates(positions, window):
    offsets = torch.arange(1 - window, 1, device=positions.device)
    return (positions[:, None] + offsets).clamp_min(-1)


def mla_attention_probs(query, latent, candidates, sink, scale):
    # The sink contributes a logit and a zero-valued vector.
    scores = torch.bmm(query.float(), latent.float().transpose(1, 2)) * scale
    scores.masked_fill_(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(query.shape[0], -1, -1)
    probs = torch.cat((scores, sink_logits), dim=-1).softmax(dim=-1)[..., :-1]
    return probs


def _make_window_candidates(first, queries, width, device):
    starts = torch.arange(first, first + queries, dtype=torch.int32, device=device)
    offsets = torch.arange(width, dtype=torch.int32, device=device)
    return starts[:, None] + offsets


def window_indices(first, queries, width, device):
    return reuse_prefill_metadata(
        device,
        ("c8_window_indices", first, queries, width),
        lambda: _make_window_candidates(first, queries, width, device),
    )


def _make_sparse_lengths(num_pages, queries, length, device):
    table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    query_ends = torch.full((1,), queries, dtype=torch.int32, device=device)
    kv_lengths = torch.full((1,), length, dtype=torch.int32, device=device)
    return table, query_ends, kv_lengths


def sparse_lengths(num_pages, queries, length, device):
    return reuse_prefill_metadata(
        device,
        ("c8_sparse_lengths", num_pages, queries, length),
        lambda: _make_sparse_lengths(num_pages, queries, length, device),
    )


# Bound the live QK/PV intermediates to four existing attention chunks.
_SOFTMAX_BATCH_CHUNKS = 4

_MAX_GATHER_BYTES = 72 * 1024 * 1024


def _window_geometry(device, first, rows, history_start, width, group_rows):
    def build():
        positions = logical_positions(first, first + rows, device)
        selected = window_candidates(positions, width)
        indices = selected - history_start if history_start else selected
        indices = indices.clamp_min(0).flatten()
        return tuple(zip(selected.split(group_rows), indices.split(group_rows * width)))

    return reuse_prefill_metadata(device, ("early_swa", first, rows, history_start, width, group_rows), build)


def attend_window_chunks(query, keys, first, history_start, width, sink, scale, latent_dim, chunk, dtype):
    """Keep each QK/PV matrix size and batch the independent softmax rows."""
    rows, heads, dim = query.shape
    keys = keys.float()
    chunk_bytes = chunk * width * dim * keys.element_size()
    group_chunks = min(_SOFTMAX_BATCH_CHUNKS, max(1, _MAX_GATHER_BYTES // chunk_bytes))
    group_rows = group_chunks * chunk
    geometry = _window_geometry(query.device, first, rows, history_start, width, group_rows)
    for group, (selected, indices) in enumerate(geometry):
        first_row = group * group_rows
        count = selected.size(0)
        gathered = keys.index_select(0, indices).view(count, width, dim)
        scores = torch.empty((count, heads, width), dtype=torch.float32, device=query.device)
        key_chunks = gathered.split(chunk)
        for j, (score_rows, selected_kv) in enumerate(zip(scores.split(chunk), key_chunks)):
            offset = j * chunk
            q = query[first_row + offset : first_row + offset + score_rows.size(0)]
            torch.bmm(q, selected_kv.transpose(1, 2), out=score_rows)
        logits = build_mla_logits(scores, selected, sink, scale)
        probabilities = logits.softmax(dim=-1)
        for j, selected_kv in enumerate(key_chunks):
            offset = j * chunk
            probs = probabilities[offset : offset + selected_kv.size(0), :, :-1]
            context = torch.bmm(probs, selected_kv[..., :latent_dim]).to(dtype)
            yield first_row + offset, context


def attend_early(query, packed, selected, seq_len, sink, scale):
    key = dequantize_c8_rows(packed.reshape(-1, packed.size(-1))[:seq_len].view(torch.uint8))
    positions = selected.masked_fill(selected < 0, seq_len)
    visible = torch.zeros((query.size(0), seq_len + 1), dtype=torch.bool, device=query.device)
    visible.scatter_(1, positions, True)
    outputs = []
    # Keep the logits bounded for the compact prefix as well.
    for q, s in zip(query.split(C8_PREFILL_MAX_HEADS, dim=1), sink.split(C8_PREFILL_MAX_HEADS)):
        logits = torch.matmul(q.float().transpose(0, 1), key.transpose(0, 1)) * scale
        logits.masked_fill_(~visible[:, :-1], -torch.inf)
        sink_logits = s[:, None, None].expand(-1, q.size(0), 1)
        probs = torch.cat((logits, sink_logits), dim=-1).softmax(-1)[..., :-1]
        context = torch.matmul(probs, key[:, :512])
        outputs.append(context.transpose(0, 1).contiguous().to(query.dtype))
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)


# Sequence length and head strides may change with every prefill chunk.
@triton.jit(do_not_specialize=["tokens", "max_head_stride", "sum_head_stride", "context_head_stride"])
def _sink_correct_into(
    context,
    row_max,
    row_sum,
    sink,
    output,
    tokens,
    first_head: tl.constexpr,
    context_token_stride: tl.constexpr,
    context_head_stride,
    context_value_stride: tl.constexpr,
    max_head_stride,
    max_token_stride: tl.constexpr,
    sum_head_stride,
    sum_token_stride: tl.constexpr,
    sink_stride: tl.constexpr,
    output_heads: tl.constexpr,
    value_dim: tl.constexpr,
    tile_rows: tl.constexpr,
):
    token = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    head = tl.program_id(1)
    active = token < tokens
    channel = tl.arange(0, value_dim)
    maximum = tl.load(row_max + head * max_head_stride + token * max_token_stride, active, other=0)
    denominator = tl.load(row_sum + head * sum_head_stride + token * sum_token_stride, active, other=1)
    bias = tl.load(sink + (first_head + head) * sink_stride)
    # The learned sink has zero value and contributes only to the softmax denominator.
    weight = tl.sigmoid(maximum + tl.log(denominator) - bias)
    source = token * context_token_stride + head * context_head_stride
    value = tl.load(context + source[:, None] + channel[None, :] * context_value_stride, active[:, None], other=0).to(
        tl.float32
    )
    destination = (token * output_heads + first_head + head) * value_dim
    tl.store(output + destination[:, None] + channel[None, :], value * weight[:, None], active[:, None])


def _write_window_output(context, row_max, row_sum, sink, output, first_head):
    """Write one attention head group into a contiguous [token, head, value] output."""
    tokens, group_heads, value_dim = context.shape
    tile_rows = 16
    _sink_correct_into[(triton.cdiv(tokens, tile_rows), group_heads)](
        context,
        row_max,
        row_sum,
        sink,
        output,
        tokens,
        first_head,
        *context.stride(),
        row_max.stride(1),
        row_max.stride(2),
        row_sum.stride(1),
        row_sum.stride(2),
        sink.stride(0),
        output.size(1),
        value_dim,
        tile_rows,
        num_warps=1,
    )


BANDED_HEADS = 16

BANDED_FUSED_HEADS = 4 * BANDED_HEADS

BANDED_MIN_QUERIES = 512

BANDED_MAX_QUERIES = 4096

BANDED_FULL_HEAD_MAX_QUERIES = 8192

C8_DENSE_NATIVE_HEAD_GROUPS = (64, 32)

C8_DENSE_MAX_QUERIES = 8192


def _pack_c8_pages(cache, block_table, block_size, num_pages):
    if HAS_TRITON and 0 < num_pages <= block_table.numel():
        from vllm_ascend.ops.triton.hy_v4_flash.gather_paged_field import (
            copy_paged_cache_lanes,
            supports_paged_cache_copy,
        )

        if supports_paged_cache_copy(cache, block_table, block_size):
            packed = copy_paged_cache_lanes(cache, block_table, num_pages * block_size, 0, C8_ROW_BYTES)
            return packed.view(num_pages, block_size, C8_ROW_BYTES)

    pages = cache.view(-1, block_size, cache.size(-1))
    # Materialize only the requested pages before stripping indexer state.
    selected_pages = pages.index_select(0, block_table[:num_pages].long())
    return selected_pages[..., :C8_ROW_BYTES].contiguous()


def attend_c8_v2(
    query,
    cache,
    block_table,
    block_size,
    selected,
    seq_len,
    sink,
    scale,
    *,
    compact_prefix,
    packed_pages=None,
    allow_wide_queries=False,
):
    # The native paging layout requires a dense C8 row. HY4 caches with
    # appended state need packing, shared by all head groups in this chunk.
    num_pages = (seq_len + block_size - 1) // block_size
    dense_shape = query.size(0) - compact_prefix >= 512 and query.size(2) == 576 and selected.size(-1) == 2048
    direct_paged = (
        not dense_shape
        and not compact_prefix
        and cache.ndim == 2
        and cache.dtype == torch.uint8
        and cache.size(-1) == C8_ROW_BYTES
        and cache.is_contiguous()
        and cache.device == query.device
        and block_table.ndim == 1
        and block_table.dtype == torch.int32
        and block_table.is_contiguous()
        and block_table.device == cache.device
        and block_size > 0
        and cache.size(0) % block_size == 0
        and 0 < num_pages <= block_table.numel()
    )
    if direct_paged:
        packed = cache.view(-1, block_size, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    else:
        if packed_pages is None:
            packed_pages = _pack_c8_pages(cache, block_table, block_size, num_pages)
        packed = packed_pages.view(num_pages, block_size, 1, C8_ROW_BYTES).view(torch.float8_e4m3fn)
    context = []
    if compact_prefix:
        early_kv_len = seq_len - query.size(0) + compact_prefix
        context.append(
            attend_early(
                query[:compact_prefix], packed, selected[:compact_prefix], early_kv_len, sink.contiguous(), scale
            )
        )
    if compact_prefix < query.size(0):
        query = query[compact_prefix:]
        indices = selected[compact_prefix:].to(torch.int32).unsqueeze(1).contiguous()
        native_dense = dense_shape and (
            query.device.type == "npu" and query.dtype == torch.bfloat16 and sink.dtype == torch.float32 and is_950()
        )
        dense_kv = packed.view(-1, 1, C8_ROW_BYTES)[:seq_len].unsqueeze(0) if dense_shape else None
        paged_layout = None
        outputs = []
        head_start = 0
        while head_start < query.size(1):
            remaining = query.size(1) - head_start
            heads = min(remaining, C8_PREFILL_MAX_HEADS)
            if native_dense:
                heads = next((group for group in C8_DENSE_NATIVE_HEAD_GROUPS if group <= remaining), heads)
            native_group = native_dense and heads in C8_DENSE_NATIVE_HEAD_GROUPS
            use_dense = dense_kv is not None and (native_group or heads in (8, 16))
            head_stop = head_start + heads
            q = query[:, head_start:head_stop].contiguous()
            if use_dense:
                kv = dense_kv
                layout = dict(layout_query="BSND", layout_kv="BSND")
            else:
                if paged_layout is None:
                    compact_table, query_ends, kv_lengths = sparse_lengths(
                        num_pages, query.size(0), seq_len, query.device
                    )
                    paged_layout = dict(
                        layout_query="TND",
                        layout_kv="PA_BSND",
                        block_table=block_table[:num_pages].view(1, -1) if direct_paged else compact_table,
                        actual_seq_lengths_query=query_ends,
                        actual_seq_lengths_kv=kv_lengths,
                    )
                kv = packed
                layout = paged_layout
            # Explicit sparse indices make query rows independent. Reuse the
            # same packed KV while keeping each native head group within the query tile limit.
            # Long-context 32-head prefill accepts up to 8192 explicit query rows.
            # Each selected index still addresses the same packed KV row.
            tiles = 1
            if native_group:
                max_queries = (
                    C8_DENSE_MAX_QUERIES
                    if allow_wide_queries and heads == 32 and not compact_prefix
                    else BANDED_MAX_QUERIES
                )
                tiles = (q.size(0) + max_queries - 1) // max_queries
            query_tiles = q.tensor_split(tiles) if tiles > 1 else (q,)
            index_tiles = indices.tensor_split(tiles) if tiles > 1 else (indices,)
            head_sink = sink[head_start:head_stop].contiguous()
            partials = []
            for q_tile, indices_tile in zip(query_tiles, index_tiles):
                partial = c8_sparse_attention(
                    q_tile.unsqueeze(0) if use_dense else q_tile,
                    kv,
                    indices_tile.unsqueeze(0) if use_dense else indices_tile,
                    head_sink,
                    scale,
                    sparse_block_size=1,
                    **layout,
                )
                partials.append(partial.squeeze(0) if use_dense else partial)
            outputs.append(partials[0] if len(partials) == 1 else torch.cat(partials, dim=0))
            head_start = head_stop
        context.append(outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1))
    return context[0] if len(context) == 1 else torch.cat(context, dim=0)


@lru_cache(maxsize=32)
def _band_mask(device, stream_id):
    # CANN expects the compressed triangular mask for sparse mode 4.
    return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu_(1)


def _prepare_banded_c8(cache, block_table, block_size, seq_len):
    num_pages = (seq_len + block_size - 1) // block_size
    if (
        HAS_TRITON
        and cache.device.type == "npu"
        and cache.dtype == torch.uint8
        and cache.is_contiguous()
        and cache.shape[-1] >= C8_ROW_BYTES
        and cache.shape[-1] % 4 == 0
        and cache.storage_offset() % 4 == 0
        and block_table.ndim == 1
        and block_table.is_contiguous()
        and block_table.device == cache.device
        and block_table.dtype in (torch.int32, torch.int64)
        and 0 < num_pages <= block_table.numel()
    ):
        from vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention import read_c8_banded

        return read_c8_banded(cache, block_table, block_size, seq_len)

    packed = _pack_c8_pages(cache, block_table, block_size, num_pages).flatten(0, 1)[:seq_len]
    key = dequantize_c8_rows(packed).to(torch.bfloat16)
    return key, key[..., :512].contiguous()


def supports_banded_window(query, sink, window):
    max_queries = (
        BANDED_FULL_HEAD_MAX_QUERIES
        if HAS_TRITON and query.ndim == 3 and query.shape[1] == BANDED_FUSED_HEADS
        else BANDED_MAX_QUERIES
    )
    return (
        query.device.type == "npu"
        and query.dtype == torch.bfloat16
        and query.ndim == 3
        and query.shape[-1] == 576
        and BANDED_MIN_QUERIES <= query.shape[0] <= max_queries
        and window == 512
        and query.shape[1] >= BANDED_HEADS
        and sink.dtype == torch.float32
        and sink.shape == (query.shape[1],)
        and is_950()
        and hasattr(torch_npu, "npu_fusion_attention")
    )


def _attend_c8_banded(query, cache, block_table, block_size, seq_len, sink, scale, window):
    key, value = _prepare_banded_c8(cache, block_table, block_size, seq_len)
    kv = key.view(1, seq_len, 1, 576)
    value = value.view(1, seq_len, 1, 512)
    stream = torch.npu.current_stream(query.device)
    mask = _band_mask(query.device, stream.npu_stream)
    outputs = []
    needs_sink_correction = query.size(1) > BANDED_HEADS
    fused_sink = needs_sink_correction and HAS_TRITON and query.device.type == "npu"
    if fused_sink:
        output = query.new_empty((query.size(0), query.size(1), 512))
    head_start = 0
    while head_start < query.size(1):
        remaining = query.size(1) - head_start
        group_heads = BANDED_HEADS
        if fused_sink:
            group_heads = next(
                size for size in (BANDED_FUSED_HEADS, 2 * BANDED_HEADS, BANDED_HEADS) if size <= remaining
            )
        heads = slice(head_start, head_start + group_heads)
        result, row_max, row_sum, *_ = torch_npu.npu_fusion_attention(
            query[:, heads].contiguous().unsqueeze(0),
            kv,
            value,
            group_heads,
            "BSND",
            atten_mask=mask,
            scale=scale,
            sparse_mode=4,
            pre_tockens=window - 1,
            next_tockens=0,
            sink=None if needs_sink_correction else sink.contiguous(),
        )
        context = result.squeeze(0)
        if fused_sink:
            _write_window_output(context, row_max, row_sum, sink, output, head_start)
            head_start = heads.stop
            continue
        if needs_sink_correction:
            # The BSND kernel on 950DT returns window-only probabilities for
            # this shape. Add the learned zero-value sink to the denominator.
            log_partition = row_max[0, :, :, 0] + row_sum[0, :, :, 0].log()
            window_weight = torch.sigmoid(log_partition.transpose(0, 1) - sink[heads])
            context = (context.float() * window_weight.unsqueeze(-1)).to(context.dtype)
        outputs.append(context)
        head_start = heads.stop
    if fused_sink:
        return output
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)


def attend_c8_window(query, cache, block_table, block_size, seq_len, sink, scale, *, window, allow_wide_queries=False):
    """Attend to full causal windows, limiting each launch to its local KV pages."""
    num_queries = query.size(0)
    if num_queries <= BANDED_MAX_QUERIES or (
        allow_wide_queries and seq_len - num_queries >= window - 1 and supports_banded_window(query, sink, window)
    ):
        return _attend_c8_window_chunk(query, cache, block_table, block_size, seq_len, sink, scale, window)
    contexts = []
    start = seq_len - query.size(0)
    for q in query.split(BANDED_MAX_QUERIES):
        start += q.size(0)
        contexts.append(_attend_c8_window_chunk(q, cache, block_table, block_size, start, sink, scale, window))
    return torch.cat(contexts, dim=0)


def _attend_c8_window_chunk(query, cache, block_table, block_size, seq_len, sink, scale, window):
    first_query = seq_len - query.size(0)
    first_page = (first_query - window + 1) // block_size
    page_offset = first_page * block_size
    first_index = first_query - window + 1 - page_offset
    window_kv_len = seq_len - page_offset
    banded = None
    if first_page >= 0 and supports_banded_window(query, sink, window):
        num_heads = query.size(1) // BANDED_HEADS * BANDED_HEADS
        banded = _attend_c8_banded(
            query[:, :num_heads],
            cache,
            block_table[first_page:],
            block_size,
            window_kv_len,
            sink[:num_heads],
            scale,
            window,
        )
        if num_heads == query.size(1):
            return banded
        query = query[:, num_heads:]
        sink = sink[num_heads:]
    # Each row has exactly window valid entries. This avoids the unsupported
    # varying effective index width of the C8 kernel at the beginning of a sequence.
    selected = window_indices(first_index, query.size(0), window, query.device)
    paged = attend_c8_v2(
        query,
        cache,
        block_table[first_page:],
        block_size,
        selected,
        seq_len - page_offset,
        sink,
        scale,
        compact_prefix=0,
    )
    return paged if banded is None else torch.cat((banded, paged), dim=1)


class PrefillAttentionOps:
    """Operator implementations selected once for a dedicated Prefill attention layer."""

    copy_pool_keys = staticmethod(indexpool_cache_ops.copy_prefill_pool_keys)
    encode_indexpool_fp8 = staticmethod(encode_indexpool_fp8_ops.encode_prefill_pool_fp8)
    gather_c8_qk = staticmethod(c8_ops.gather_prefill_c8_qk)
    gather_c8_rows = staticmethod(c8_ops.gather_c8_rows_torch)
    read_prefill_pool = staticmethod(indexpool_cache_ops.read_prefill_pool)
    write_c8_rows = staticmethod(write_c8_rows_ops.write_prefill_c8_rows)

    @staticmethod
    def build_mla_logits(scores, candidates, sink, scale):
        """Build FP32 logits with the learned sink in the last column."""
        logits = (scores.float() * scale).masked_fill(candidates[:, None, :] < 0, -torch.inf)
        sink_logits = sink.view(1, -1, 1).expand(scores.shape[0], -1, -1)
        return torch.cat((logits, sink_logits), dim=-1)

    @staticmethod
    def gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply BF16 sigmoid and multiplication before CANN's MXFP8 quantizer."""
        product = value * gate_logits.sigmoid()
        quantized, scale = torch_npu.npu_dynamic_mx_quant(
            product, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT
        )
        return quantized, scale.view(torch.uint8)


_LOGIT_TILE = 512


@triton.jit(do_not_specialize=["rows", "width", "candidate_row_stride"])
def _build_mla_logits(
    scores,
    candidates,
    sink,
    logits,
    rows,
    width,
    candidate_row_stride,
    CANDIDATE_COL_STRIDE: tl.constexpr,
    SINK_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    SCALE: tl.constexpr,
    TILE: tl.constexpr,
    SHORT_ROW: tl.constexpr,
):
    start = tl.program_id(0) * TILE
    offsets = start + tl.arange(0, TILE)
    row_width = width + 1
    if SHORT_ROW:
        row = offsets // row_width
        column = offsets % row_width
    else:
        # A tile spans at most two rows. Divide once per program.
        column = start % row_width + tl.arange(0, TILE)
        crosses_row = column >= row_width
        row = start // row_width + crosses_row.to(tl.int32)
        column = tl.where(crosses_row, column - row_width, column)
    live = row < rows
    is_sink = column == width
    is_candidate = live & ~is_sink

    candidate_offset = row // HEADS * candidate_row_stride + column * CANDIDATE_COL_STRIDE
    candidate = tl.load(candidates + candidate_offset, is_candidate, -1)
    score = tl.load(scores + offsets - row, is_candidate, 0.0)
    sink_score = tl.load(sink + row % HEADS * SINK_STRIDE, live & is_sink, 0.0)

    logit = tl.where(candidate >= 0, score * SCALE, float("-inf"))
    tl.store(logits + offsets, tl.where(is_sink, sink_score, logit), live)


def build_mla_logits(scores, candidates, sink, scale):
    """Build contiguous FP32 logits with the learned sink in the final column."""
    queries, heads, width = scores.shape
    logits = torch.empty((queries, heads, width + 1), dtype=torch.float32, device=scores.device)
    _build_mla_logits[(triton.cdiv(logits.numel(), _LOGIT_TILE),)](
        scores,
        candidates,
        sink,
        logits,
        queries * heads,
        width,
        *candidates.stride(),
        sink.stride(0),
        heads,
        scale,
        _LOGIT_TILE,
        width + 1 < _LOGIT_TILE,
        num_warps=1,
        multibuffer=False,
    )
    return logits


def _assemble_window_query(q_nope, q_rope, window_query):
    """Only overwrite the private projection after expanded-window dispatch succeeds."""
    if window_query is None:
        return torch.cat((q_nope, q_rope), dim=-1)
    window_query[..., q_nope.shape[-1] :].copy_(q_rope)
    return window_query


def attend_expanded_window(
    q_nope, q_rope, cache, meta, weight, sink, scale, *, block_size, projection_weights=None, window_query=None
):
    """Prefill-only MLA using the checkpoint's 256-wide per-head projections."""
    if (
        block_size <= 0
        or cache.shape[0] % block_size != 0
        or not meta.prefill_reqs
        or not all(meta.prefill_reqs)
        or meta.query_start_loc[0] != 0
        or not 512 <= q_nope.shape[0] <= 12288
        or q_nope.device.type != "npu"
        or q_nope.dtype != torch.bfloat16
        or q_rope.dtype != torch.bfloat16
        or cache.dtype != torch.uint8
        or cache.shape[-1] < C8_ROW_BYTES
        or cache.shape[-1] % 4
        or cache.storage_offset() % 4
        or not cache.is_contiguous()
        or not meta.block_table.is_contiguous()
        or meta.block_table.dtype not in (torch.int32, torch.int64)
        or weight.dtype != torch.bfloat16
        or weight.shape != (64 * (192 + 256), 512)
    ):
        return None

    from cann_ops_transformer.ops import flash_attn, flash_attn_metadata

    stream = torch.npu.current_stream(q_nope.device)
    plan_key = (stream.npu_stream, block_size)
    cached = meta.expanded_window_plan
    if cached is None or cached[0] != plan_key:
        win_left = 511
        q_lengths, kv_ends, spans = [], [0], []
        for start, end, seq_len in zip(meta.query_start_loc, meta.query_start_loc[1:], meta.seq_lens):
            q_len = end - start
            prefix = seq_len - q_len
            if q_len <= 0 or prefix < 0 or seq_len > meta.block_table.shape[1] * block_size:
                return None
            # Gather whole pages from the first visible token's page. The window mask excludes earlier rows.
            page_start = max(0, prefix - win_left) // block_size
            kv_len = seq_len - page_start * block_size
            q_lengths.append(q_len)
            spans.append((page_start, kv_len))
            kv_ends.append(kv_ends[-1] + kv_len)
        # Bound expanded K/V workspace for many simultaneously scheduled requests.
        if not spans or kv_ends[-1] > 15360:
            return None
        kv_lengths = [length for _, length in spans]
        attrs = dict(
            cu_seqlens_q=torch.tensor(meta.query_start_loc, dtype=torch.int32, device=q_nope.device),
            cu_seqlens_kv=torch.tensor(kv_ends, dtype=torch.int32, device=q_nope.device),
            seqused_q=torch.tensor(q_lengths, dtype=torch.int32, device=q_nope.device),
            seqused_kv=torch.tensor(kv_lengths, dtype=torch.int32, device=q_nope.device),
            max_seqlen_q=max(q_lengths),
            max_seqlen_kv=max(kv_lengths),
            mask_mode=4,
            win_left=win_left,
            win_right=0,
            layout_q="TND",
            layout_kv="TND",
            layout_out="TND",
        )
        plan = flash_attn_metadata(64, 64, 256, head_dim_v=256, **attrs)
        cached = (plan_key, spans, attrs, plan)
        meta.expanded_window_plan = cached
    _, spans, attrs, plan = cached

    rows = [
        read_c8_banded(cache, meta.block_table[request, first_page:], block_size, kv_len)[0]
        for request, (first_page, kv_len) in enumerate(spans)
    ]
    packed = rows[0] if len(rows) == 1 else torch.cat(rows)
    latent, k_rope = packed.split((512, 64), dim=-1)
    latent = latent.contiguous()
    if projection_weights is None:
        if torch_npu.get_npu_format(weight) != ACL_FORMAT_ND:
            weight = torch_npu.npu_format_cast(weight, ACL_FORMAT_ND)
        projected = torch.nn.functional.linear(latent, weight).view(-1, 64, 448)
        k_nope, value = projected.split((192, 256), dim=-1)
        key = torch.cat((k_nope, k_rope.unsqueeze(1).expand(-1, 64, -1)), dim=-1)
    else:
        key_weight, value_weight = projection_weights
        key = torch.nn.functional.linear(latent, key_weight).view(-1, 64, 256)
        value = torch.nn.functional.linear(latent, value_weight).view(-1, 64, 256)
        key[..., 192:].copy_(k_rope.unsqueeze(1))
    query = _assemble_window_query(q_nope, q_rope, window_query)
    output, _ = flash_attn(
        query,
        key,
        value.contiguous(),
        sinks=sink,
        attn_mask=_band_mask(q_nope.device, stream.npu_stream).view(torch.int8),
        metadata=plan,
        softmax_scale=scale,
        return_softmax_lse=False,
        **attrs,
    )
    return output
