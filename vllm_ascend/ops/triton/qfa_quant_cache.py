# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A3 QFA preparation with direct PA_NZ writes."""

from typing import NamedTuple

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.qfa_kv_scatter import _is_pow2
from vllm_ascend.ops.triton.triton_utils import extract_slice, get_element, get_ub_size_bytes, get_vectorcore_num


@triton.jit
def _round_int8(x):
    # FP32 spacing is one around this even bias, so addition rounds to nearest even.
    RNE_BIAS: tl.constexpr = 1.5 * (1 << 23)
    rounded = (x + RNE_BIAS) - RNE_BIAS
    return rounded.to(tl.float16).cast(tl.int8, overflow_mode="saturate")


@triton.jit
def _dynamic_quant(x):
    # Keep a row dimension even for one K head so division follows vector FP32 rounding.
    peak = tl.max(tl.abs(x), axis=1)
    gain = tl.div_rn(127.0, tl.maximum(peak, 1.0e-30))
    quant = _round_int8(x * gain[:, None])
    return quant, peak * (1.0 / 127.0)


@triton.jit
def _quantize_v(values, scale):
    scaled = tl.div_rn(values.to(tl.float32), scale)
    return _round_int8(tl.maximum(-128.0, tl.minimum(127.0, scaled)))


@triton.jit
def _is_dense_run(pages, offsets, page, pos, num_pages, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    dense = (page >= 0) & (page < num_pages) & (pos >= 0) & (pos <= BLOCK - ROWS)
    for i in tl.static_range(1, ROWS):
        dense = dense & (get_element(pages, (i,)) == page) & (get_element(offsets, (i,)) == pos + i)
    return dense


@triton.jit
def _store_dense_kv(cache, payload, page, pos, BLOCK: tl.constexpr, PITCH: tl.constexpr):
    k_cache, k_descale, v_cache = cache
    keys, scales, values = payload
    # tl.arange and tl.reshape require tile dimensions fixed at compile time for each specialization.
    ROWS: tl.constexpr = keys.shape[0]
    WIDTH: tl.constexpr = keys.shape[1]
    # PA_NZ stores [fragment, token, lane] within each head. Transpose the tile on chip.
    rows = tl.arange(0, ROWS)
    fragments = tl.arange(0, WIDTH // 32)
    base = page * PITCH + pos * 32
    target = base + fragments[:, None, None] * (BLOCK * 32) + rows[None, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    k_tile = tl.reshape(keys, (ROWS, WIDTH // 32, 32))
    v_tile = tl.reshape(values, (ROWS, WIDTH // 32, 32))
    tl.store(k_cache + target, tl.permute(k_tile, (1, 0, 2)))
    tl.store(v_cache + target, tl.permute(v_tile, (1, 0, 2)))
    tl.store(k_descale + page * (PITCH // 4) + pos + rows, scales)


@triton.jit
def _scatter_kv(cache, payload, pages, offsets, num_pages, BLOCK: tl.constexpr, PITCH: tl.constexpr):
    k_cache, k_descale, v_cache = cache
    keys, scales, values = payload
    ROWS: tl.constexpr = keys.shape[0]
    WIDTH: tl.constexpr = keys.shape[1]
    # Flatten before slicing so the compiler keeps quantization outside the scatter loop.
    flat_k = tl.reshape(keys, (ROWS * WIDTH,))
    flat_v = tl.reshape(values, (ROWS * WIDTH,))
    nz = tl.arange(0, WIDTH // 32)[:, None] * (BLOCK * 32) + tl.arange(0, 32)[None, :]
    for i in range(ROWS):
        page = get_element(pages, (i,)).to(tl.int64)
        pos = get_element(offsets, (i,))
        if (page >= 0) & (page < num_pages) & (pos >= 0) & (pos < BLOCK):
            target = page * PITCH + pos * 32 + nz
            k_row = extract_slice(flat_k, (i * WIDTH,), (WIDTH,), (1,))
            v_row = extract_slice(flat_v, (i * WIDTH,), (WIDTH,), (1,))
            tl.store(k_cache + target, tl.reshape(k_row, (WIDTH // 32, 32)))
            tl.store(v_cache + target, tl.reshape(v_row, (WIDTH // 32, 32)))
            tl.store(k_descale + page * (PITCH // 4) + pos, get_element(scales, (i,)))


@triton.jit
def _cache_single_slot(inputs, cache, num_pages, BLOCK: tl.constexpr, PITCH: tl.constexpr):
    k_src, v_src, v_scale, page_src, pos_src = inputs
    k_cache, k_descale, v_cache = cache
    WIDTH: tl.constexpr = k_src.shape[0]
    page = tl.load(page_src).to(tl.int64)
    pos = tl.load(pos_src)
    if (page >= 0) & (page < num_pages) & (pos >= 0) & (pos < BLOCK):
        frag = tl.arange(0, WIDTH // 32)[:, None]
        target = page * PITCH + pos * 32 + frag * BLOCK * 32 + tl.arange(0, 32)[None, :]
        key = tl.load(k_src).to(tl.float32)
        key_i8, scale = _dynamic_quant(tl.reshape(key, (1, WIDTH)))
        tl.store(k_cache + target, tl.reshape(key_i8, (WIDTH // 32, 32)))
        tl.store(k_descale + page * (PITCH // 4) + pos + tl.arange(0, 1), scale)
        value = tl.load(v_src)
        value_i8 = _quantize_v(value, tl.load(v_scale))
        tl.store(v_cache + target, tl.reshape(value_i8, (WIDTH // 32, 32)))


@triton.jit
def _cache_kv_tile(
    inputs, cache, start, tokens, num_pages, BLOCK: tl.constexpr, PITCH: tl.constexpr, FULL: tl.constexpr
):
    k_src, v_src, v_scale, page_src, pos_src = inputs
    ROWS: tl.constexpr = k_src.shape[0]
    if FULL:
        pages = tl.load(page_src)
        offsets = tl.load(pos_src)
        keys = tl.load(k_src)
        values = tl.load(v_src)
    else:
        # A negative page keeps padded rows out of both write paths.
        live = start + tl.arange(0, ROWS) < tokens
        pages = tl.load(page_src, live, -1)
        offsets = tl.load(pos_src, live, 0)
        keys = tl.load(k_src, live[:, None], 0.0)
        values = tl.load(v_src, live[:, None], 0.0)

    keys_i8, scales = _dynamic_quant(keys.to(tl.float32))
    values_i8 = _quantize_v(values, tl.load(v_scale))
    page = get_element(pages, (0,)).to(tl.int64)
    pos = get_element(offsets, (0,))
    payload = (keys_i8, scales, values_i8)
    if _is_dense_run(pages, offsets, page, pos, num_pages, BLOCK, ROWS):
        _store_dense_kv(cache, payload, page, pos, BLOCK, PITCH)
    else:
        _scatter_kv(cache, payload, pages, offsets, num_pages, BLOCK, PITCH)


@triton.jit
def _quantize_q_tile(
    query_io,
    start,
    head,
    tokens,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
    FULL: tl.constexpr,
):
    q_ptr, qo_ptr, qs_ptr, Q_TOKEN_STRIDE, Q_HEAD_STRIDE, Q_CHANNEL_STRIDE = query_io
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, DIM)
    src = (
        q_ptr
        + start * Q_TOKEN_STRIDE
        + head * Q_HEAD_STRIDE
        + rows[:, None] * Q_TOKEN_STRIDE
        + cols[None, :] * Q_CHANNEL_STRIDE
    )
    dst = qo_ptr + (start * HEADS + head) * DIM + rows[:, None] * (HEADS * DIM) + cols[None, :]
    # Write descales directly in [head, token] order.
    descales = qs_ptr + head.to(tl.int64) * tokens + start + rows
    if FULL:
        query = tl.load(src)
    else:
        live = start + rows < tokens
        query = tl.load(src, live[:, None], 0.0)
    query_i8, scales = _dynamic_quant(query.to(tl.float32))
    if FULL:
        tl.store(dst, query_i8)
        tl.store(descales, scales)
    else:
        tl.store(dst, query_i8, live[:, None])
        tl.store(descales, scales, live)


@triton.jit(do_not_specialize=["tokens", "nq", "nk", "num_pages"])
def _qfa_quant_cache_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    scale_ptr,
    page_ptr,
    pos_ptr,
    kc_ptr,
    kd_ptr,
    vc_ptr,
    qo_ptr,
    qs_ptr,
    tokens,
    nq,
    nk,
    num_pages,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PITCH: tl.constexpr,
    Q_TOKEN_STRIDE: tl.constexpr,
    Q_HEAD_STRIDE: tl.constexpr,
    Q_CHANNEL_STRIDE: tl.constexpr,
    K_TOKEN_STRIDE: tl.constexpr,
    K_HEAD_STRIDE: tl.constexpr,
    K_CHANNEL_STRIDE: tl.constexpr,
    V_TOKEN_STRIDE: tl.constexpr,
    V_HEAD_STRIDE: tl.constexpr,
    V_CHANNEL_STRIDE: tl.constexpr,
    SCALE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    OFFSET_STRIDE: tl.constexpr,
    ROWS: tl.constexpr,
    KV_ROWS: tl.constexpr,
    FULL: tl.constexpr,
):
    """Write the KV cache and quantize Q in two offset loops within one launch."""
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    cols = tl.arange(0, DIM)

    for task in range(pid, nk, grid):
        index = task
        if KV_ROWS > 1:
            # Give each core adjacent tiles to spread periodic page crossings.
            index = pid * (nk // grid) + tl.minimum(pid, nk % grid) + task // grid
        start = (index // KV_HEADS * KV_ROWS).to(tl.int64)
        head = index % KV_HEADS

        # Point at this head in the first page. K/V use bytes, descales use FP32 elements.
        k_cache = kc_ptr + head * DIM * BLOCK
        v_cache = vc_ptr + head * DIM * BLOCK
        k_descale = kd_ptr + head * BLOCK
        cache = (k_cache, k_descale, v_cache)
        v_scale = scale_ptr + head * SCALE_STRIDE
        key = k_ptr + start * K_TOKEN_STRIDE + head * K_HEAD_STRIDE
        value = v_ptr + start * V_TOKEN_STRIDE + head * V_HEAD_STRIDE
        page = page_ptr + start * PAGE_STRIDE
        pos = pos_ptr + start * OFFSET_STRIDE

        if KV_ROWS > 1:
            rows = tl.arange(0, KV_ROWS)
            keys = key + rows[:, None] * K_TOKEN_STRIDE + cols[None, :] * K_CHANNEL_STRIDE
            values = value + rows[:, None] * V_TOKEN_STRIDE + cols[None, :] * V_CHANNEL_STRIDE
            tile = (keys, values, v_scale, page + rows * PAGE_STRIDE, pos + rows * OFFSET_STRIDE)
            _cache_kv_tile(tile, cache, start, tokens, num_pages, BLOCK, PITCH, FULL)
        else:
            slot = (key + cols * K_CHANNEL_STRIDE, value + cols * V_CHANNEL_STRIDE, v_scale, page, pos)
            _cache_single_slot(slot, cache, num_pages, BLOCK, PITCH)

    query_io = (q_ptr, qo_ptr, qs_ptr, Q_TOKEN_STRIDE, Q_HEAD_STRIDE, Q_CHANNEL_STRIDE)
    # Q task j belongs to (nk + j) % grid, including when nk is smaller than the grid.
    q_start = (pid + grid - nk % grid) % grid
    for q_task in range(q_start, nq, grid):
        q_head = q_task % Q_HEADS
        q_token = (q_task // Q_HEADS * ROWS).to(tl.int64)
        _quantize_q_tile(query_io, q_token, q_head, tokens, Q_HEADS, DIM, ROWS, FULL)


def _tile_rows(
    width: int, input_bytes: int, block: int, tokens: int, heads: int, kv_heads: int, cores: int
) -> tuple[int, int]:
    """Balance the combined Q/K/V workload subject to UB and page limits."""
    # Budget FP32 conversion, abs, scaling and rounding, plus FP16 and INT8 casts.
    fp32_bytes, fp16_bytes, int8_bytes = 4, 2, 1
    bytes_per_element = input_bytes + 4 * fp32_bytes + fp16_bytes + int8_bytes
    row_bytes = width * bytes_per_element + 2 * fp32_bytes  # peak and gain
    capacity = max(1, get_ub_size_bytes() // row_bytes)
    rows = 1 << (capacity.bit_length() - 1)
    # Both loops share the grid. Counting only KV would over-split small GQA batches.
    # A single slot already processes two rows (K and V) without tile/scatter overhead.
    per_core = triton.cdiv(tokens * (heads + 2 * kv_heads), cores)
    if per_core <= 2:
        return rows, 1
    # Round the work target up to amortize scatter setup, but never round UB or page limits up.
    kv_capacity = max(1, min(rows // 2, block, tokens))
    return rows, min(triton.next_power_of_2(per_core), 1 << (kv_capacity.bit_length() - 1))


class _QfaKey(NamedTuple):
    dtype: torch.dtype
    heads: int
    kv_heads: int
    dim: int
    block: int
    pitch: int
    rows: int
    kv_rows: int
    full: bool


def _tiles(tokens, heads, kv_heads, dim, dtype, block, cores, unit_stride=True):
    rows, kv_rows = _tile_rows(dim, dtype.itemsize, block, tokens, heads, kv_heads, cores)
    if not unit_stride:
        kv_rows = 1
    if kv_rows == 1:
        rows = max(1, rows // 2)
    return rows, kv_rows, kv_rows > 1 and tokens % rows == 0


class _QfaQuantCache(AscendTritonJitKernel[_QfaKey]):
    kernel = _qfa_quant_cache_kernel
    bind_launch_inputs = False

    def get_warmup_keys(self, dtype, heads, kv_heads, dim, block, pitch) -> list[_QfaKey]:
        cores = get_vectorcore_num()
        rows, _ = _tile_rows(dim, dtype.itemsize, block, 1, heads, kv_heads, cores)
        # Once the per-core work exceeds the tile capacity, only FULL can
        # change. Include one more Q tile to cover both sides of that boundary.
        limit = max(rows, cores * rows // (heads + 2 * kv_heads) + 1) + rows
        variants = dict.fromkeys(_tiles(n, heads, kv_heads, dim, dtype, block, cores) for n in range(1, limit + 1))
        return [_QfaKey(dtype, heads, kv_heads, dim, block, pitch, *variant) for variant in variants]

    def warmup_inputs(self, compile_key: _QfaKey):
        dtype, heads, kv_heads, dim, block, pitch, rows, kv_rows, full = compile_key
        # Compilation only needs pointer types and strides. Token and page
        # counts are runtime arguments, so no model-sized buffers are needed.
        tensor = TritonWarmupTensor
        return dict(
            q=tensor(dtype, shape=(1, heads, dim)),
            k=tensor(dtype, shape=(1, kv_heads, dim)),
            v=tensor(dtype, shape=(1, kv_heads, dim)),
            scale=tensor(torch.float32),
            page=tensor(torch.int64),
            pos=tensor(torch.int64),
            kc=tensor(
                torch.int8, shape=(1, kv_heads, dim // 32, block, 32), strides=(pitch, dim * block, block * 32, 32, 1)
            ),
            kd=tensor(torch.float32),
            vc=tensor(torch.int8),
            qo=tensor(torch.int8),
            qs=tensor(torch.float32),
            tiles=(rows, kv_rows, full),
        )

    @kernel_launcher
    def __call__(self, q, k, v, scale, page, pos, kc, kd, vc, qo, qs, tiles=None) -> LaunchSpec:
        tokens, heads, dim = q.shape
        kv_heads = k.shape[1]
        num_pages, _, _, block, _ = kc.shape
        cores = get_vectorcore_num()
        if tiles is None:
            tiles = _tiles(
                tokens, heads, kv_heads, dim, q.dtype, block, cores, q.stride(2) == k.stride(2) == v.stride(2) == 1
            )
        rows, kv_rows, full = tiles
        nq = triton.cdiv(tokens, rows) * heads
        nk = triton.cdiv(tokens, kv_rows) * kv_heads
        return (min(cores, nq + nk),), dict(
            q_ptr=q,
            k_ptr=k,
            v_ptr=v,
            scale_ptr=scale,
            page_ptr=page,
            pos_ptr=pos,
            kc_ptr=kc,
            kd_ptr=kd,
            vc_ptr=vc,
            qo_ptr=qo,
            qs_ptr=qs,
            tokens=tokens,
            nq=nq,
            nk=nk,
            num_pages=num_pages,
            Q_HEADS=heads,
            KV_HEADS=kv_heads,
            DIM=dim,
            BLOCK=block,
            PITCH=kc.stride(0),
            Q_TOKEN_STRIDE=q.stride(0),
            Q_HEAD_STRIDE=q.stride(1),
            Q_CHANNEL_STRIDE=q.stride(2),
            K_TOKEN_STRIDE=k.stride(0),
            K_HEAD_STRIDE=k.stride(1),
            K_CHANNEL_STRIDE=k.stride(2),
            V_TOKEN_STRIDE=v.stride(0),
            V_HEAD_STRIDE=v.stride(1),
            V_CHANNEL_STRIDE=v.stride(2),
            SCALE_STRIDE=scale.stride(0),
            PAGE_STRIDE=page.stride(0),
            OFFSET_STRIDE=pos.stride(0),
            ROWS=rows,
            KV_ROWS=kv_rows,
            FULL=full,
        )


_QFA_QUANT_CACHE = _QfaQuantCache()


def register_qfa_quant_cache_warmup(dtype, heads, kc):
    """Use the bound packet view, including its physical page padding."""
    _, kv_heads, fragments, block, lanes = kc.shape
    _QFA_QUANT_CACHE.register_warmup(dtype, heads, kv_heads, fragments * lanes, block, kc.stride(0))


def qfa_quant_cache(q, k, v, v_scale, pages, offsets, kc, kd, vc):
    """Quantize Q, K and V for A3 QFA and update the supplied PA_NZ packet in place.

    Return INT8 Q and FP32 [heads, tokens] descales. Active destinations must
    be unique. Out-of-range pages or offsets suppress both cache writes.
    The caller supplies matching token counts, one scale per KV head and
    same-device QFA packet views from create_cache_component_views.
    Each head contains a power-of-two number of 32-byte fragments.
    """
    tokens, heads, dim = q.shape
    if dim % 32 or not _is_pow2(dim // 32):
        raise ValueError(f"QFA requires a power-of-two number of 32-byte fragments, got head_size={dim}.")
    kv_heads = k.shape[1]
    qo = torch.empty(q.shape, dtype=torch.int8, device=q.device)
    qs = torch.empty((heads, tokens), dtype=torch.float32, device=q.device)
    if tokens:
        _QFA_QUANT_CACHE(q, k, v, v_scale.view(kv_heads), pages, offsets, kc, kd, vc, qo, qs)
    return qo, qs
