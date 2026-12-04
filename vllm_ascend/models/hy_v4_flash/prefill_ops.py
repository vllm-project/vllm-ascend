# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HY4 Flash Prefill attention fusions."""

from functools import lru_cache

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.device_config import is_950
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, dequantize_c8_rows
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg

from .attention_ops import (
    C8_PREFILL_MAX_HEADS,
    c8_sparse_attention,
    logical_positions,
    reuse_prefill_metadata,
    sparse_lengths,
    window_candidates,
    window_indices,
)
from .attention_ops import build_mla_logits as _build_window_logits
from .cache import copy_prefill_pool_keys as copy_pool_keys
from .cache import gather_c8_rows_torch as gather_c8_rows
from .cache import gather_prefill_c8_qk as gather_c8_qk
from .cache import read_prefill_pool
from .cache import write_prefill_c8_rows as write_c8_rows
from .indexpool_ops import encode_prefill_pool_fp8 as encode_indexpool_fp8

__all__ = [
    "attend_c8_v2",
    "attend_c8_window",
    "attend_window_chunks",
    "build_mla_logits",
    "copy_pool_keys",
    "encode_indexpool_fp8",
    "gate_dynamic_mx_quant",
    "gather_c8_qk",
    "gather_c8_rows",
    "pack_attention_projections",
    "read_prefill_pool",
    "write_c8_rows",
]


@triton.jit
def _split_rope_projection(
    projection, main, rotary, rows, program, MAIN: tl.constexpr, ROPE: tl.constexpr, BLOCK: tl.constexpr
):
    row = program * BLOCK + tl.arange(0, BLOCK)
    a = tl.arange(0, triton.next_power_of_2(MAIN))
    b = tl.arange(0, ROPE)
    base = row[:, None] * (MAIN + ROPE)
    first = tl.load(projection + base + a[None, :], (row[:, None] < rows) & (a[None, :] < MAIN), other=0)
    second = tl.load(projection + base + MAIN + b[None, :], row[:, None] < rows, other=0)
    tl.store(main + row[:, None] * MAIN + a[None, :], first, (row[:, None] < rows) & (a[None, :] < MAIN))
    tl.store(rotary + row[:, None] * ROPE + b[None, :], second, row[:, None] < rows)


@triton.jit(do_not_specialize=["rows", "q_programs"])
def _pack_attention_projections(
    q,
    kv,
    q_nope,
    q_pe,
    kv_latent,
    k_pe,
    rows,
    q_programs,
    HEADS: tl.constexpr,
    NOPE: tl.constexpr,
    LATENT: tl.constexpr,
    ROPE: tl.constexpr,
    Q_TILE: tl.constexpr,
    KV_TILE: tl.constexpr,
):
    program = tl.program_id(0)
    if program < q_programs:
        _split_rope_projection(q, q_nope, q_pe, rows * HEADS, program, NOPE, ROPE, Q_TILE)
    else:
        _split_rope_projection(kv, kv_latent, k_pe, rows, program - q_programs, LATENT, ROPE, KV_TILE)


def pack_attention_projections(query, kv, rope_dim):
    rows, heads, q_width = query.shape
    nope_dim = q_width - rope_dim
    latent_dim = kv.shape[-1] - rope_dim
    q_nope = query.new_empty((rows, heads, nope_dim))
    q_pe = query.new_empty((rows, heads * rope_dim))
    latent = kv.new_empty((rows, latent_dim))
    k_pe = kv.new_empty((rows, rope_dim))
    kv_tile = 8
    # Keep each Q tile at most as large as the 16-head path.
    q_tile = min(triton.next_power_of_2(heads), 16) * kv_tile
    q_programs = triton.cdiv(rows * heads, q_tile)
    _pack_attention_projections[(q_programs + triton.cdiv(rows, kv_tile),)](
        query,
        kv,
        q_nope,
        q_pe,
        latent,
        k_pe,
        rows,
        q_programs,
        heads,
        nope_dim,
        latent_dim,
        rope_dim,
        q_tile,
        kv_tile,
    )
    return q_nope, q_pe, latent, k_pe


def build_mla_logits(scores, candidates, sink, scale):
    """Build FP32 logits with the learned sink in the last column."""
    logits = (scores.float() * scale).masked_fill(candidates[:, None, :] < 0, -torch.inf)
    sink_logits = sink.view(1, -1, 1).expand(scores.shape[0], -1, -1)
    return torch.cat((logits, sink_logits), dim=-1)


def gate_dynamic_mx_quant(value: torch.Tensor, gate_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply BF16 sigmoid and multiplication before CANN's MXFP8 quantizer."""
    product = value * gate_logits.sigmoid()
    quantized, scale = torch_npu.npu_dynamic_mx_quant(
        product, dst_type=torch.float8_e4m3fn, scale_alg=DynamicMXQuantScaleAlg.MAX_EXPONENT
    )
    return quantized, scale.view(torch.uint8)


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
        logits = _build_window_logits(scores, selected, sink, scale)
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
        from .cache import copy_paged_cache_lanes, supports_paged_cache_copy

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
        from .cache import read_c8_banded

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
