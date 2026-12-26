# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize directly into PCP send storage and scatter rank packets into PA_NZ."""

import torch
from vllm.triton_utils import tl, triton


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


@triton.jit(do_not_specialize=["rows", "prefix", "received"])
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
    received,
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
    # Keep the rank-major slot mapping intact, skipping each duplicated
    # decode prefix. Read those tokens once from this rank's local buffer.
    tail = rows - prefix
    for work in range(tl.program_id(0), (received + prefix) * HEADS, tl.num_programs(0)):
        token = work // HEADS
        head = work % HEADS
        rank = token // tail
        row = token % tail
        slot_idx = rank * rows + prefix + row
        base = rank * tail * HEADS * (2 * DIM + 4)
        item = row * HEADS + head
        count = tail * HEADS
        data = packet_ptr
        scales = descale_ptr
        if HAS_PREFIX:
            if token >= received:
                slot_idx = token - received
                base = 0
                item = slot_idx * HEADS + head
                count = prefix * HEADS
                data = local_ptr
                scales = local_descale_ptr
        slot = tl.load(slots_ptr + slot_idx * SLOT_STRIDE).to(tl.int64)
        if slot >= 0:
            block = slot // PAGE
            pos = slot % PAGE
            frag = tl.arange(0, DIM // 32)[:, None]
            lane = tl.arange(0, 32)[None, :]
            src = base + item * DIM + frag * 32 + lane
            dst = (
                block * BLOCK_STRIDE
                + head.to(tl.int64) * HEAD_STRIDE
                + pos * POS_STRIDE
                + frag.to(tl.int64) * FRAG_STRIDE
                + lane
            )
            tl.store(key_ptr + dst, tl.load(data + src))
            tl.store(value_ptr + dst, tl.load(data + count * DIM + src))
            kd = tl.load(scales + base // 4 + count * (DIM // 2) + item)
            tl.store(scale_ptr + block * SCALE_BLOCK + head * SCALE_HEAD + pos * SCALE_POS, kd)


def quantize_pcp_kv(key: torch.Tensor, value: torch.Tensor, v_scale: torch.Tensor, prefix: int):
    """Return send and local byte views sharing one allocation."""
    rows, heads, dim = key.shape
    if value.shape != key.shape or not 0 <= prefix < rows or not heads or not dim or dim % 32 or dim & (dim - 1):
        raise ValueError("Invalid PCP K/V shape or replicated prefix")
    if v_scale.numel() != heads or not v_scale.is_contiguous():
        raise ValueError("PCP requires one contiguous V scale per KV head")
    packet = torch.empty((rows * heads * (2 * dim + 4),), device=key.device, dtype=torch.int8)
    tile = 16
    _quantize_pcp_kv_kernel[(min(65535, (rows * heads + tile - 1) // tile),)](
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
    if not 0 <= prefix < rows or slots.ndim != 1 or slots.numel() == 0:
        raise ValueError("Invalid PCP slot mapping or prefix")
    received = slots.numel() // rows * (rows - prefix)
    width = heads * (2 * dim + 4)
    if (
        slots.numel() % rows
        or packet.numel() != received * width
        or local.numel() != prefix * width
        or packet.dtype != torch.int8
        or local.dtype != torch.int8
        or not packet.is_contiguous()
        or not local.is_contiguous()
        or kd.shape != (k.shape[0], heads, page, 1)
        or kd.dtype != torch.float32
        or v.shape != k.shape
        or k.stride() != v.stride()
        or lanes != 32
        or k.stride(-1) != 1
    ):
        raise ValueError("Invalid PCP packet or PA_NZ cache layout")
    # Avoid passing a null pointer for an empty local segment.
    if not prefix:
        local = packet
    _scatter_pcp_kv_kernel[(min(65535, (received + prefix) * heads),)](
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
        received,
        heads,
        dim,
        page,
        *k.stride()[:4],
        *kd.stride()[:3],
        slots.stride(0),
        prefix > 0,
    )
