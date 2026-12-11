# SPDX-License-Identifier: Apache-2.0
"""C8 query preparation and strided cache writes for QSA and its indexer."""

import math

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_QUANT_MAX as C8_QUANT_MAX,
)
from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_MIN as C8_SCALE_MIN,
)
from vllm_ascend.models.qwen4_exp.c8_formats import (
    qsa_int8_c8_indexer_cache_views as qsa_c8_indexer_cache_views,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


def quantize_qsa_rows(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-token/head INT8 reference, also used for small queries."""
    if rows.ndim != 3 or rows.shape[-1] == 0 or not rows.is_floating_point():
        raise ValueError("QSA quantization requires floating [tokens, heads, dim] rows")
    values = rows.float()
    scales = (values.abs().amax(dim=-1) / C8_QUANT_MAX).clamp_min(C8_SCALE_MIN)
    codes = (values / scales.unsqueeze(-1)).round().clamp(-C8_QUANT_MAX, C8_QUANT_MAX).to(torch.int8)
    return codes, scales


QLI_V2_QUERY_HEADS = 32
QLI_V2_MAX_QUERY_HEADS = 64


@triton.jit
def _quantize_c8_query(
    query,
    codes,
    scales,
    num_rows,
    blocks_per_core,
    DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    channels = tl.arange(0, DIM)
    for block in range(blocks_per_core):
        rows = (tl.program_id(0) * blocks_per_core + block) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        valid = rows < num_rows
        offsets = rows[:, None] * DIM + channels[None, :]
        values = tl.load(query + offsets, valid[:, None], other=0).to(tl.float32)
        # Match the PyTorch FP32 scale and division so halfway values reach
        # nearbyint with the same round-to-nearest-even semantics.
        scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
        rounded = tl.extra.cann.libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
        codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
        tl.store(codes + offsets, codes_i8, valid[:, None])
        tl.store(scales + rows, scale, valid)


def quantize_qsa_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse C8 query quantization with the reference FP32 division and rounding."""
    if (
        query.device.type != "npu"
        or query.ndim != 3
        or query.dtype != torch.bfloat16
        or query.shape[-1] not in (128, 256)
        or not query.numel()
    ):
        return quantize_qsa_rows(query)
    tokens, heads, dim = query.shape
    codes = torch.empty(query.shape, dtype=torch.int8, device=query.device)
    scales = torch.empty((tokens, heads), dtype=torch.float32, device=query.device)
    rows = tokens * heads
    block_rows = 16
    blocks = triton.cdiv(rows, block_rows)
    cores = min(blocks, get_vectorcore_num())
    _quantize_c8_query[(cores,)](
        query.contiguous(),
        codes,
        scales,
        rows,
        triton.cdiv(blocks, cores),
        DIM=dim,
        BLOCK_ROWS=block_rows,
        QUANT_MAX=float(C8_QUANT_MAX),
        SCALE_MIN=C8_SCALE_MIN,
    )
    return codes, scales


@triton.jit
def _prepare_qli_metadata_inputs_kernel(
    block_table,
    token_to_req,
    query_positions,
    sequence_lengths,
    cu_query,
    visible_groups,
    row_table,
    rows,
    num_requests,
    table_width,
    table_row_stride,
    table_column_stride,
    request_stride,
    position_stride,
    length_stride,
    TABLE_BLOCK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    row = tl.program_id(0)
    request = tl.load(token_to_req + row * request_stride).to(tl.int64)
    # Torch indexing wraps negative in-range request IDs.
    request = tl.where(request < 0, request + num_requests, request)
    position = tl.load(query_positions + row * position_stride)
    length = tl.load(sequence_lengths + request * length_stride)
    # Triton signed division truncates toward zero. Match torch floor division.
    compressed_length = tl.where(length >= 0, length // COMPRESS_RATIO, (length + 1) // COMPRESS_RATIO - 1)
    visible = tl.minimum(tl.maximum(position + 1, 0) // COMPRESS_RATIO, compressed_length)
    tl.store(visible_groups + row, visible.to(tl.int32))
    tl.store(cu_query + row, row)
    if row == 0:
        tl.store(cu_query + rows, rows)
    columns = tl.arange(0, TABLE_BLOCK)
    pages = tl.load(
        block_table + request * table_row_stride + columns * table_column_stride, columns < table_width, other=0
    )
    tl.store(row_table + row * table_width + columns, pages, columns < table_width)


def prepare_qli_metadata_inputs(
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the independent query rows consumed by the C8 QLI v2 TND ABI."""
    rows = query_positions.shape[0]
    if query_positions.device.type != "npu" or not HAS_TRITON or not rows:
        requests = token_to_req.long()
        visible = torch.minimum(
            (query_positions + 1).clamp_min(0).floor_divide(compress_ratio),
            sequence_lengths[requests].floor_divide(compress_ratio),
        ).to(torch.int32)
        cu_query = torch.arange(rows + 1, dtype=torch.int32, device=query_positions.device)
        return cu_query, visible, block_table[requests].contiguous()
    table_width = block_table.shape[1]
    cu_query = torch.empty((rows + 1,), dtype=torch.int32, device=query_positions.device)
    visible = torch.empty((rows,), dtype=torch.int32, device=query_positions.device)
    row_table = torch.empty((rows, table_width), dtype=block_table.dtype, device=block_table.device)
    _prepare_qli_metadata_inputs_kernel[(rows,)](
        block_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        cu_query,
        visible,
        row_table,
        rows,
        block_table.shape[0],
        table_width,
        *block_table.stride(),
        token_to_req.stride(0),
        query_positions.stride(0),
        sequence_lengths.stride(0),
        TABLE_BLOCK=triton.next_power_of_2(table_width),
        COMPRESS_RATIO=compress_ratio,
        num_warps=1,
    )
    return cu_query, visible, row_table


@triton.jit
def _quantize_and_pad_qli_query(
    query,
    padded_codes,
    padded_scales,
    weights,
    num_tokens,
    rows_per_core,
    active_tiles,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    HEAD_WEIGHT: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    channels = tl.arange(0, DIM)
    all_heads = tl.arange(0, PADDED_HEADS)
    init_weights = tl.where(all_heads < HEADS, HEAD_WEIGHT, 0.0).to(tl.float16)
    for offset in range(rows_per_core):
        token = tl.program_id(0) + offset * tl.num_programs(0)
        if token < num_tokens:
            dest_base = token * PADDED_HEADS
            if HEADS < PADDED_HEADS:
                tl.store(
                    padded_codes + (dest_base + all_heads)[:, None] * DIM + channels[None, :],
                    tl.zeros((PADDED_HEADS, DIM), dtype=tl.int8),
                )
                tl.store(
                    padded_scales + dest_base + all_heads,
                    tl.full((PADDED_HEADS,), 1.0, dtype=tl.float16),
                )
            tl.store(weights + dest_base + all_heads, init_weights)
            for tile in range(active_tiles):
                heads = tile * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
                active = heads < HEADS
                src_rows = token * HEADS + heads
                values = tl.load(
                    query + src_rows[:, None] * DIM + channels[None, :],
                    active[:, None],
                    other=0.0,
                ).to(tl.float32)
                # Keep a 2-D tile so Vector-unit FP32 div_rn matches PyTorch
                # round-to-nearest-even semantics on halfway values.
                scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=1), QUANT_MAX), SCALE_MIN)
                rounded = tl.extra.cann.libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
                codes_i8 = tl.minimum(tl.maximum(rounded, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                dest_rows = dest_base + heads
                tl.store(
                    padded_codes + dest_rows[:, None] * DIM + channels[None, :],
                    codes_i8,
                    active[:, None],
                )
                tl.store(padded_scales + dest_rows, scale.to(tl.float16), active)


def _has_liv2_4head_ext() -> bool:
    try:
        import _liv2_4head_ext  # noqa: F401

        return True
    except ImportError:
        return False


def qli_padded_query_heads(heads: int) -> int:
    """Return the smallest A2/A3 QLI v2 head tile covering ``heads``.

    Uses native (4, 8, 16, 32, 64) tiles when the 4-head CANN custom op
    extension (``_liv2_4head_ext``) is available, otherwise pads to (32, 64)
    for the baseline ``vllm_ascend_C`` operator ABI.
    """
    if _has_liv2_4head_ext():
        for tile in (4, 8, 16, 32, 64):
            if heads <= tile:
                return tile
        return QLI_V2_MAX_QUERY_HEADS
    return QLI_V2_QUERY_HEADS if heads <= QLI_V2_QUERY_HEADS else QLI_V2_MAX_QUERY_HEADS


def prepare_qli_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Q and prepare the 32- or 64-head layout consumed by QLI v2."""
    tokens, heads, dim = query.shape
    padded_heads = qli_padded_query_heads(heads)
    shape = (tokens, padded_heads)
    weight = 1.0 / math.sqrt(dim)
    # Inactive heads receive zero weight so padding cannot change scores.
    if (
        query.device.type == "npu"
        and HAS_TRITON
        and query.dtype == torch.bfloat16
        and dim == 128
        and tokens > 0
        and 0 < heads <= QLI_V2_MAX_QUERY_HEADS
    ):
        padded_codes = torch.empty((*shape, dim), dtype=torch.int8, device=query.device)
        padded_scales = torch.empty(shape, dtype=torch.float16, device=query.device)
        weights = torch.empty_like(padded_scales)
        cores = min(tokens, get_vectorcore_num())
        head_block = min(triton.next_power_of_2(max(heads, 2)), 16)
        _quantize_and_pad_qli_query[(cores,)](
            query.contiguous(),
            padded_codes,
            padded_scales,
            weights,
            tokens,
            triton.cdiv(tokens, cores),
            triton.cdiv(heads, head_block),
            HEADS=heads,
            DIM=dim,
            PADDED_HEADS=padded_heads,
            HEAD_BLOCK=head_block,
            HEAD_WEIGHT=weight,
            QUANT_MAX=float(C8_QUANT_MAX),
            SCALE_MIN=C8_SCALE_MIN,
        )
        return padded_codes, padded_scales, weights
    codes, scales = quantize_qsa_rows(query)
    padded_codes = torch.zeros((*shape, dim), dtype=torch.int8, device=query.device)
    padded_codes[:, :heads].copy_(codes)
    padded_scales = torch.ones(shape, dtype=torch.float16, device=query.device)
    padded_scales[:, :heads].copy_(scales)
    weights = torch.zeros_like(padded_scales)
    weights[:, :heads] = weight
    return padded_codes, padded_scales, weights


@triton.jit
def _store_c8_rows(
    rows,
    slots,
    codes,
    scales,
    static_scale,
    row_stride,
    head_stride,
    dim_stride,
    code_page_stride,
    code_token_stride,
    code_head_stride,
    scale_page_stride,
    scale_token_stride,
    scale_head_stride,
    num_rows,
    CAPACITY: tl.constexpr,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
    STATIC_V: tl.constexpr,
):
    dim = tl.arange(0, BLOCK)
    total = num_rows * HEADS
    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        head = idx % HEADS
        row = idx // HEADS
        slot = tl.load(slots + row).to(tl.int64)
        if (slot >= 0) & (slot < CAPACITY):
            page = slot // PAGE
            token = slot % PAGE
            src_base = row.to(tl.int64) * row_stride + head * head_stride
            dst_base = page * code_page_stride + token * code_token_stride + head * code_head_stride
            if EVEN_DIM:
                values = tl.load(rows + src_base + dim * dim_stride).to(tl.float32)
                if STATIC_V:
                    scale = tl.load(static_scale + head * DIM + dim)
                else:
                    scale = tl.maximum(tl.max(tl.abs(values), 0) / QUANT_MAX, SCALE_MIN)
                quantized = tl.extra.cann.libdevice.nearbyint(values / scale)
                quantized = tl.minimum(tl.maximum(quantized, -128 if STATIC_V else -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(codes + dst_base + dim, quantized)
            else:
                dmask = dim < DIM
                values = tl.load(rows + src_base + dim * dim_stride, dmask, other=0).to(tl.float32)
                if STATIC_V:
                    scale = tl.load(static_scale + head * DIM + dim, dmask, other=1)
                else:
                    scale = tl.maximum(tl.max(tl.abs(values), 0) / QUANT_MAX, SCALE_MIN)
                quantized = tl.extra.cann.libdevice.nearbyint(values / scale)
                quantized = tl.minimum(tl.maximum(quantized, -128 if STATIC_V else -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(codes + dst_base + dim, quantized, dmask)
            if not STATIC_V:
                tl.store(
                    scales + page * scale_page_stride + token * scale_token_stride + head * scale_head_stride,
                    scale,
                )


@triton.jit
def _store_c8_kv_rows(
    keys,
    values,
    slots,
    key_codes,
    value_codes,
    key_scales,
    v_scale,
    k_row_stride,
    k_head_stride,
    k_dim_stride,
    v_row_stride,
    v_head_stride,
    v_dim_stride,
    kc_page_stride,
    kc_token_stride,
    kc_head_stride,
    vc_page_stride,
    vc_token_stride,
    vc_head_stride,
    ks_page_stride,
    ks_token_stride,
    ks_head_stride,
    num_rows,
    CAPACITY: tl.constexpr,
    PAGE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_DIM: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    SCALE_MIN: tl.constexpr,
):
    dim = tl.arange(0, BLOCK)
    dmask = dim < DIM
    total = num_rows * HEADS
    if HEADS == 1:
        vs_cached = tl.load(v_scale + dim) if EVEN_DIM else tl.load(v_scale + dim, dmask, other=1)
    for idx in range(tl.program_id(0), total, tl.num_programs(0)):
        head = idx % HEADS
        row = idx // HEADS
        slot = tl.load(slots + row).to(tl.int64)
        if (slot >= 0) & (slot < CAPACITY):
            page = slot // PAGE
            token = slot % PAGE
            k_src = row.to(tl.int64) * k_row_stride + head * k_head_stride
            v_src = row.to(tl.int64) * v_row_stride + head * v_head_stride
            kc_dst = page * kc_page_stride + token * kc_token_stride + head * kc_head_stride
            vc_dst = page * vc_page_stride + token * vc_token_stride + head * vc_head_stride
            if EVEN_DIM:
                k_val = tl.load(keys + k_src + dim * k_dim_stride).to(tl.float32)
                k_sc = tl.maximum(tl.max(tl.abs(k_val), 0) / QUANT_MAX, SCALE_MIN)
                k_q = tl.extra.cann.libdevice.nearbyint(k_val / k_sc)
                k_q = tl.minimum(tl.maximum(k_q, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(key_codes + kc_dst + dim, k_q)
                tl.store(
                    key_scales + page * ks_page_stride + token * ks_token_stride + head * ks_head_stride,
                    k_sc,
                )
                v_val = tl.load(values + v_src + dim * v_dim_stride).to(tl.float32)
                vs_row = vs_cached if HEADS == 1 else tl.load(v_scale + head * DIM + dim)
                v_q = tl.extra.cann.libdevice.nearbyint(v_val / vs_row)
                v_q = tl.minimum(tl.maximum(v_q, -128), QUANT_MAX).to(tl.int8)
                tl.store(value_codes + vc_dst + dim, v_q)
            else:
                k_val = tl.load(keys + k_src + dim * k_dim_stride, dmask, other=0).to(tl.float32)
                k_sc = tl.maximum(tl.max(tl.abs(k_val), 0) / QUANT_MAX, SCALE_MIN)
                k_q = tl.extra.cann.libdevice.nearbyint(k_val / k_sc)
                k_q = tl.minimum(tl.maximum(k_q, -QUANT_MAX), QUANT_MAX).to(tl.int8)
                tl.store(key_codes + kc_dst + dim, k_q, dmask)
                tl.store(
                    key_scales + page * ks_page_stride + token * ks_token_stride + head * ks_head_stride,
                    k_sc,
                )
                v_val = tl.load(values + v_src + dim * v_dim_stride, dmask, other=0).to(tl.float32)
                vs_row = vs_cached if HEADS == 1 else tl.load(v_scale + head * DIM + dim, dmask, other=1)
                v_q = tl.extra.cann.libdevice.nearbyint(v_val / vs_row)
                v_q = tl.minimum(tl.maximum(v_q, -128), QUANT_MAX).to(tl.int8)
                tl.store(value_codes + vc_dst + dim, v_q, dmask)


def store_qsa_c8_kv_rows(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor,
    slots: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    v_scale: torch.Tensor,
) -> None:
    """Fuse dynamic INT8 K (with FP32 scale) and static per-channel INT8 V cache writes."""
    if (
        key_cache.ndim != 4
        or value_cache.shape != key_cache.shape
        or key_cache.dtype != torch.int8
        or value_cache.dtype != torch.int8
    ):
        raise ValueError("QSA C8 K/V store requires matching 4-D INT8 caches")
    if (
        key_scales.shape != (key_cache.shape[0], key_cache.shape[2], key_cache.shape[1])
        or key_scales.dtype != torch.float32
        or key_scales.device != key_cache.device
        or not key_scales[0].is_contiguous()
    ):
        raise ValueError("QSA C8 K scales must match the physical cache pages and heads")
    if (
        keys.ndim != 3
        or values.shape != keys.shape
        or keys.shape[1:] != key_cache.shape[2:]
        or keys.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or values.dtype != keys.dtype
    ):
        raise ValueError("QSA C8 K/V rows must match cache heads, head dim and floating dtype")
    if (
        key_cache.device.type != "npu"
        or value_cache.device != key_cache.device
        or keys.device != key_cache.device
        or values.device != key_cache.device
        or slots.device != key_cache.device
    ):
        raise ValueError("QSA C8 K/V store requires all tensors on the same NPU")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA C8 store requires integer slots")
    if (
        v_scale.shape != keys.shape[1:]
        or v_scale.dtype != torch.float32
        or v_scale.device != key_cache.device
        or not v_scale.is_contiguous()
    ):
        raise ValueError("QSA V store requires dense FP32 [KV heads,dim] calibrated scales")
    slots = slots.reshape(-1)
    updates = min(slots.shape[0], keys.shape[0])
    if not updates:
        return
    scales_view = key_scales.transpose(1, 2)
    dim = key_cache.shape[-1]
    block = triton.next_power_of_2(dim)
    total = updates * keys.shape[1]
    cores = min(total, get_vectorcore_num())
    _store_c8_kv_rows[(cores,)](
        keys,
        values,
        slots,
        key_cache,
        value_cache,
        scales_view,
        v_scale,
        *keys.stride(),
        *values.stride(),
        *key_cache.stride()[:3],
        *value_cache.stride()[:3],
        *scales_view.stride(),
        updates,
        CAPACITY=key_cache.shape[0] * key_cache.shape[1],
        PAGE=key_cache.shape[1],
        HEADS=key_cache.shape[2],
        DIM=dim,
        BLOCK=block,
        EVEN_DIM=dim == block,
        QUANT_MAX=C8_QUANT_MAX,
        SCALE_MIN=C8_SCALE_MIN,
        num_warps=4,
    )


def store_qsa_c8_rows(
    cache: torch.Tensor,
    slots: torch.Tensor,
    rows: torch.Tensor,
    *,
    indexer: bool = False,
    v_scale: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
) -> None:
    """Quantize normalized/rotated rows directly into a scheduler-owned page."""
    if cache.ndim != 4:
        raise ValueError("QSA C8 storage requires a 4-D cache")
    if indexer:
        if key_scales is not None or v_scale is not None:
            raise ValueError("QSA C8 indexer stores its scales in the key page")
        codes, scales = qsa_c8_indexer_cache_views(cache)
    elif v_scale is None:
        if (
            key_scales is None
            or key_scales.shape != (cache.shape[0], cache.shape[2], cache.shape[1])
            or key_scales.dtype != torch.float32
            or key_scales.device != cache.device
            or not key_scales[0].is_contiguous()
        ):
            raise ValueError("QSA C8 K scales must match the physical cache pages and heads")
        codes, scales = cache, key_scales.transpose(1, 2)
    else:
        if key_scales is not None:
            raise ValueError("QSA C8 V store takes only calibrated V scales")
        codes, scales = cache, None
    if codes.ndim != 4 or codes.dtype != torch.int8 or rows.ndim != 3 or rows.shape[1:] != codes.shape[2:]:
        raise ValueError("QSA C8 rows must match cache heads and logical head dimension")
    if cache.device.type != "npu" or rows.device != cache.device or slots.device != cache.device:
        raise ValueError("QSA C8 store requires rows, slots and cache on the same NPU")
    if rows.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("QSA C8 store requires BF16/FP16/FP32 input")
    if slots.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA C8 store requires integer slots")
    if v_scale is not None and (
        v_scale.shape != rows.shape[1:]
        or v_scale.dtype != torch.float32
        or v_scale.device != cache.device
        or not v_scale.is_contiguous()
    ):
        raise ValueError("QSA V store requires dense FP32 [KV heads,dim] calibrated scales")
    slots = slots.reshape(-1)
    updates = min(slots.shape[0], rows.shape[0])
    if not updates:
        return
    dim = codes.shape[-1]
    block = triton.next_power_of_2(dim)
    total = updates * rows.shape[1]
    cores = min(total, get_vectorcore_num())
    _store_c8_rows[(cores,)](
        rows,
        slots,
        codes,
        scales if scales is not None else codes,
        scales if v_scale is None else v_scale,
        *rows.stride(),
        *codes.stride()[:3],
        *(scales.stride() if scales is not None else codes.stride()[:3]),
        updates,
        CAPACITY=codes.shape[0] * codes.shape[1],
        PAGE=codes.shape[1],
        HEADS=codes.shape[2],
        DIM=dim,
        BLOCK=block,
        EVEN_DIM=dim == block,
        QUANT_MAX=C8_QUANT_MAX,
        SCALE_MIN=C8_SCALE_MIN,
        STATIC_V=v_scale is not None,
        num_warps=4,
    )
