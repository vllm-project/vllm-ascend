# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize directly into PCP send storage and scatter rank packets into PA_NZ."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.pcp_kv_cache import _get_pcp_kv_cache_rows
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

QFA_INT8_NZ_DIM_FRAG = 32
_LANE_BYTES = tl.constexpr(QFA_INT8_NZ_DIM_FRAG)


def _pcp_grid(tasks: int) -> tuple[int]:
    # Both kernels stride over the remaining tasks by tl.num_programs(0).
    init_device_properties_triton()
    return (min(tasks, get_vectorcore_num()),)


@triton.jit(do_not_specialize=["rows", "prefix"])
def _quantize_pcp_kv_kernel(
    key_ptr,
    value_ptr,
    scale_ptr,
    packet_ptr,
    descale_ptr,
    rows,
    prefix,
    KEY_T: tl.constexpr,
    KEY_H: tl.constexpr,
    KEY_D: tl.constexpr,
    VALUE_T: tl.constexpr,
    VALUE_H: tl.constexpr,
    VALUE_D: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    # Each segment has contiguous K, V and FP32 descale sections. Only the
    # first segment goes on the wire. Replicated decodes stay at the end.
    send_heads = (rows - prefix) * HEADS
    for block in range(tl.program_id(0), tl.cdiv(rows * HEADS, TILE), tl.num_programs(0)):
        idx = block * TILE + tl.arange(0, TILE)
        token = idx // HEADS
        head = idx % HEADS
        cols = tl.arange(0, DIM)
        live = token < rows
        k = tl.load(
            key_ptr + (token * KEY_T + head * KEY_H)[:, None] + cols[None, :] * KEY_D, live[:, None], other=0
        ).to(tl.float32)
        v = tl.load(
            value_ptr + (token * VALUE_T + head * VALUE_H)[:, None] + cols[None, :] * VALUE_D, live[:, None], other=0
        ).to(tl.float32)
        v_scale = tl.load(scale_ptr + head).to(tl.float32)
        peak = tl.max(tl.abs(k), axis=1)
        gain = tl.div_rn(127.0, tl.maximum(peak, 1.0e-30))
        ki = tl.extra.cann.libdevice.nearbyint(k * gain[:, None])
        vi = tl.extra.cann.libdevice.nearbyint(tl.div_rn(v, v_scale[:, None]))
        vi = tl.minimum(tl.maximum(vi, -128.0), 127.0)
        if HAS_PREFIX:
            local = token < prefix
            base = tl.where(local, send_heads * (2 * DIM + 4), 0)
            item = tl.where(local, idx, idx - prefix * HEADS)
            count = tl.where(local, prefix * HEADS, send_heads)
        else:
            base = 0
            item = idx
            count = send_heads
        off = (base + item * DIM)[:, None] + cols[None, :]
        tl.store(packet_ptr + off, ki.to(tl.int8), live[:, None])
        tl.store(packet_ptr + (base + (item + count) * DIM)[:, None] + cols[None, :], vi.to(tl.int8), live[:, None])
        tl.store(descale_ptr + base // 4 + count * (DIM // 2) + item, peak * (1.0 / 127.0), live)


@triton.jit(do_not_specialize=["rows", "prefix", "rank_tiles", "gathered_tiles", "total_tiles"])
def _scatter_pcp_kv_kernel(
    packet_ptr,
    descale_ptr,
    local_ptr,
    local_descale_ptr,
    slots_ptr,
    key_ptr,
    value_ptr,
    scale_ptr,
    rows,
    prefix,
    rank_tiles,
    gathered_tiles,
    total_tiles,
    TILE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    FRAG_STRIDE: tl.constexpr,
    POS_STRIDE: tl.constexpr,
    SCALE_BLOCK: tl.constexpr,
    SCALE_HEAD: tl.constexpr,
    SCALE_POS: tl.constexpr,
    SLOT_STRIDE: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
):
    # Tile each rank separately so one tile always reads a single K/V/scale packet.
    tail = rows - prefix
    cols = tl.arange(0, DIM)
    nz_cols = (cols // _LANE_BYTES).to(tl.int64) * FRAG_STRIDE + cols % _LANE_BYTES
    for task in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        rank = task // rank_tiles
        first = (task % rank_tiles) * TILE
        slot_start = rank * rows + prefix
        count = tail * HEADS
        base = rank * count * (2 * DIM + 4)
        data = packet_ptr
        scales = descale_ptr
        if HAS_PREFIX:
            # Schedule the local prefix once, after all gathered tiles.
            if task >= gathered_tiles:
                first = (task - gathered_tiles) * TILE
                slot_start = 0
                count = prefix * HEADS
                base = 0
                data = local_ptr
                scales = local_descale_ptr

        item = first + tl.arange(0, TILE)
        head = item % HEADS
        slot_idx = slot_start + item // HEADS
        slot = tl.load(slots_ptr + slot_idx * SLOT_STRIDE, item < count, other=-1).to(tl.int64)
        live = slot >= 0
        block = slot // PAGE
        pos = slot % PAGE
        src = base + item[:, None] * DIM + cols[None, :]
        dst_row = block * BLOCK_STRIDE + head.to(tl.int64) * HEAD_STRIDE + pos * POS_STRIDE
        dst = dst_row[:, None] + nz_cols[None, :]
        k = tl.load(data + src, live[:, None], other=0)
        v = tl.load(data + count * DIM + src, live[:, None], other=0)
        kd = tl.load(scales + base // 4 + count * (DIM // 2) + item, live, other=0)
        tl.store(key_ptr + dst, k, live[:, None])
        tl.store(value_ptr + dst, v, live[:, None])
        tl.store(scale_ptr + block * SCALE_BLOCK + head * SCALE_HEAD + pos * SCALE_POS, kd, live)


def quantize_pcp_kv(key: torch.Tensor, value: torch.Tensor, v_scale: torch.Tensor, prefix: int):
    """Return send and local byte views sharing one allocation."""
    rows, heads, dim = key.shape
    if (
        value.shape != key.shape
        or not 0 <= prefix < rows
        or not heads
        or not dim
        or dim % QFA_INT8_NZ_DIM_FRAG
        or dim & (dim - 1)
    ):
        raise ValueError("Invalid PCP K/V shape or replicated prefix")
    if v_scale.numel() != heads or not v_scale.is_contiguous():
        raise ValueError("PCP requires one contiguous V scale per KV head")
    packet = torch.empty((rows * heads * (2 * dim + 4),), device=key.device, dtype=torch.int8)
    tile = 16
    grid = _pcp_grid(triton.cdiv(rows * heads, tile))
    _quantize_pcp_kv_kernel[grid](
        key,
        value,
        v_scale,
        packet,
        packet.view(torch.float32),
        rows,
        prefix,
        *key.stride(),
        *value.stride(),
        heads,
        dim,
        tile,
        prefix > 0,
    )
    end = (rows - prefix) * heads * (2 * dim + 4)
    return packet[:end], packet[end:]


def scatter_pcp_kv(packet: torch.Tensor, local: torch.Tensor, slots: torch.Tensor, kv_cache, rows: int, prefix: int):
    """Consume the AllGather output and optional local prefix without unpacking."""
    k, kd, v = kv_cache
    _, heads, frags, page, lanes = k.shape
    dim = frags * lanes
    ranks = slots.numel() // rows
    received = ranks * (rows - prefix)
    width = heads * (2 * dim + 4)
    if slots.ndim != 1 or packet.numel() != received * width:
        raise ValueError("Invalid PCP packet size or slot mapping")
    if not packet.is_contiguous() or k.stride() != v.stride():
        raise ValueError("Invalid PCP packet or cache strides")
    # Avoid passing a null pointer for an empty local segment.
    if not prefix:
        local = packet
    init_device_properties_triton()
    cores = get_vectorcore_num()
    # Each task moves both K and V. Budget their address and payload tiles together.
    tile = _get_pcp_kv_cache_rows((received + prefix) * heads, cores, dim, packet.element_size(), num_cache_tensors=2)
    rank_tiles = triton.cdiv((rows - prefix) * heads, tile)
    gathered_tiles = ranks * rank_tiles
    total_tiles = gathered_tiles + triton.cdiv(prefix * heads, tile)
    grid = (min(total_tiles, cores),)
    _scatter_pcp_kv_kernel[grid](
        packet,
        packet.view(torch.float32),
        local,
        local.view(torch.float32),
        slots,
        k,
        v,
        kd,
        rows,
        prefix,
        rank_tiles,
        gathered_tiles,
        total_tiles,
        tile,
        heads,
        dim,
        page,
        *k.stride()[:4],
        *kd.stride()[:3],
        slots.stride(0),
        prefix > 0,
    )
