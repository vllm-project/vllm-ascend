# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quantize local Q while publishing K, K descale and V into PCP packet caches."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import extract_slice


@triton.jit
def _dynamic_rows(values):
    maximum = tl.max(tl.abs(values), axis=1)
    multiplier = tl.div_rn(127.0, tl.maximum(maximum, 1e-30))
    rounded = tl.extra.cann.libdevice.nearbyint(values * multiplier[:, None])
    return tl.maximum(-127.0, tl.minimum(127.0, rounded)).to(tl.int8), maximum * (1.0 / 127.0)


@triton.jit
def _publish(
    address,
    slots_ptr,
    start,
    tokens,
    capacity,
    head,
    key,
    scale,
    value,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PITCH: tl.constexpr,
):
    rows = tl.arange(0, ROWS)
    fragments = tl.arange(0, WIDTH // 32)
    slots = tl.load(slots_ptr + start + rows, mask=start + rows < tokens, other=-1)
    first = tl.load(slots_ptr + start)
    valid = (slots >= 0) & (slots < capacity)
    dense = tl.min((valid & (slots == first + rows)).to(tl.int32), axis=0)
    k_base = address.to(tl.pointer_type(tl.int8))
    ks_base = (address + HEADS * WIDTH * BLOCK).to(tl.pointer_type(tl.float32))
    v_base = k_base + HEADS * (WIDTH + 4) * BLOCK
    if (dense != 0) & (first % BLOCK + ROWS <= BLOCK):
        # PA_NZ is contiguous across tokens within a fragment, but only inside one page.
        page = (first // BLOCK).to(tl.int64) * PITCH
        pos = first % BLOCK
        offset = head * WIDTH * BLOCK + pos * 32 + fragments[:, None] * (BLOCK * 32) + tl.arange(0, ROWS * 32)[None, :]
        tl.store(k_base + page + offset, key)
        tl.store(v_base + page + offset, value)
        tl.store(ks_base + page // 4 + head * BLOCK + pos + rows, scale)
    else:
        # Prefix hits, page boundaries, reordered requests and -1 padding can all split a tile.
        # A masked 2-D scatter can drop fragments on A3. Predicate the entire
        # token instead, then store all 32-byte lanes without a payload mask.
        for row in range(0, tl.minimum(ROWS, tokens - start)):
            slot = tl.load(slots_ptr + start + row)
            if (slot >= 0) & (slot < capacity):
                row_page = (slot // BLOCK).to(tl.int64) * PITCH
                row_pos = slot % BLOCK
                base = row_page + head * WIDTH * BLOCK + row_pos * 32
                dst = base + fragments[:, None] * (BLOCK * 32) + tl.arange(0, 32)[None, :]
                tl.store(k_base + dst, extract_slice(key, (0, row * 32), (WIDTH // 32, 32), (1, 1)))
                tl.store(v_base + dst, extract_slice(value, (0, row * 32), (WIDTH // 32, 32), (1, 1)))
                scale_dst = row_page // 4 + head * BLOCK + row_pos + tl.arange(0, 1)
                tl.store(ks_base + scale_dst, extract_slice(scale, (row,), (1,), (1,)))


@triton.jit
def _push_tiles(
    first,
    k_ptr,
    v_ptr,
    v_scale_ptr,
    replicas_ptr,
    slots_ptr,
    tokens,
    capacity,
    rank,
    slot_stride,
    WORKERS: tl.constexpr,
    PEERS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PITCH: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
):
    rows = tl.arange(0, ROWS)
    features = tl.arange(0, WIDTH)
    for index in range(first, tl.cdiv(tokens, ROWS) * HEADS, WORKERS):
        start = index // HEADS * ROWS
        head = index % HEADS
        token = start + rows
        source = head * WIDTH + features[None, :]
        key, scale = _dynamic_rows(
            tl.load(k_ptr + token[:, None] * K_STRIDE + source, mask=token[:, None] < tokens, other=0).to(tl.float32)
        )
        value = tl.load(v_ptr + token[:, None] * V_STRIDE + source, mask=token[:, None] < tokens, other=0).to(
            tl.float32
        )
        normalized = tl.div_rn(value, tl.load(v_scale_ptr + head))
        rounded = tl.extra.cann.libdevice.nearbyint(tl.maximum(-128.0, tl.minimum(127.0, normalized)))
        key_nz = tl.reshape(tl.permute(tl.reshape(key, (ROWS, WIDTH // 32, 32)), (1, 0, 2)), (WIDTH // 32, ROWS * 32))
        value_nz = tl.reshape(
            tl.permute(tl.reshape(rounded.to(tl.int8), (ROWS, WIDTH // 32, 32)), (1, 0, 2)),
            (WIDTH // 32, ROWS * 32),
        )
        for dest in tl.static_range(PEERS):
            # Addresses start with self. Slot rows are in group rank order.
            receiver = (rank + dest) % PEERS
            _publish(
                tl.load(replicas_ptr + dest),
                slots_ptr + receiver * slot_stride,
                start,
                tokens,
                capacity,
                head,
                key_nz,
                scale,
                value_nz,
                HEADS,
                WIDTH,
                ROWS,
                BLOCK,
                PITCH,
            )


@triton.jit(do_not_specialize=["tokens", "q_tokens", "slot_stride", "capacity"])
def _qfa_pcp_prepare(
    q_ptr,
    k_ptr,
    v_ptr,
    v_scale_ptr,
    q8_ptr,
    q_scale_ptr,
    replicas_ptr,
    slots_ptr,
    tokens,
    q_tokens,
    capacity,
    rank,
    slot_stride,
    Q_WORKERS: tl.constexpr,
    KV_WORKERS: tl.constexpr,
    PEERS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PITCH: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr,
    V_STRIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if Q_WORKERS > 0:
        if pid < Q_WORKERS:
            for index in range(pid, tl.cdiv(q_tokens, ROWS) * Q_HEADS, Q_WORKERS):
                head = index % Q_HEADS
                token = index // Q_HEADS * ROWS + tl.arange(0, ROWS)
                cols = head * WIDTH + tl.arange(0, WIDTH)[None, :]
                mask = token[:, None] < q_tokens
                x = tl.load(q_ptr + token[:, None] * Q_STRIDE + cols, mask=mask, other=0)
                quant, scale = _dynamic_rows(x.to(tl.float32))
                tl.store(q8_ptr + token[:, None] * (Q_HEADS * WIDTH) + cols, quant, mask=mask)
                tl.store(q_scale_ptr + head * q_tokens + token, scale, mask=token < q_tokens)
    if KV_WORKERS > 0:
        if pid >= Q_WORKERS:
            _push_tiles(
                pid - Q_WORKERS,
                k_ptr,
                v_ptr,
                v_scale_ptr,
                replicas_ptr,
                slots_ptr,
                tokens,
                capacity,
                rank,
                slot_stride,
                KV_WORKERS,
                PEERS,
                KV_HEADS,
                WIDTH,
                ROWS,
                BLOCK,
                PITCH,
                K_STRIDE,
                V_STRIDE,
            )


def prepare_qfa_pcp(
    query,
    key,
    value,
    v_scale,
    addresses,
    slots,
    rank,
    pages,
    block,
    pitch,
    *,
    programs=None,
    out=None,
):
    """Write all addressable PCP caches in place and return local Q and NT descales.

    The caller owns the mappings and fences both ranks before consuming KV.
    slots[receiver, token] is the physical slot of this sender's token there.
    With zero Q programs the Q path is compiled out and no Q buffers are allocated.
    Explicit KV-only benchmarks can supply a single destination to isolate one store path.
    """
    q_tokens, q_heads, width = query.shape
    tokens, heads, _ = key.shape
    peers = addresses.numel()
    single_writer = peers == 1 and programs is not None and programs[0] == 0 and programs[1] > 0
    if (
        (q_heads, heads, width) != (32, 2, 256)
        or key.shape != (tokens, heads, width)
        or value.shape != key.shape
        or not 0 <= q_tokens <= tokens
        or pages <= 0
        or block <= 0
        or pitch % 4 != 0
        or pitch < heads * block * (2 * width + 4)
        or (peers not in (2, 4) and not single_writer)
        or addresses.ndim != 1
        or slots.shape != (peers, tokens)
        or slots.stride(1) != 1
        or not 0 <= rank < peers
        or v_scale.numel() != heads
        or v_scale.dtype != torch.float32
        or slots.dtype not in (torch.int32, torch.int64)
        or addresses.dtype != torch.int64
        or not addresses.is_contiguous()
        or any(t.device != key.device for t in (query, value, v_scale, addresses, slots))
        or any(t.dtype != torch.bfloat16 or t.stride()[1:] != (width, 1) for t in (query, key, value))
    ):
        raise ValueError("Invalid PCP QFA packet inputs")
    if programs is None:
        cores = torch.npu.get_device_properties(query.device).vector_core_num
        programs = (cores // 2, cores - cores // 2)
    if out is None and programs[0] == 0:
        out = (None, None)
    elif out is None:
        out = (
            torch.empty(query.shape, dtype=torch.int8, device=query.device),
            torch.empty((q_heads, q_tokens), dtype=torch.float32, device=query.device),
        )
    elif (
        out[0].shape != query.shape
        or out[1].shape != (q_heads, q_tokens)
        or out[0].dtype != torch.int8
        or out[1].dtype != torch.float32
        or any(t.device != query.device or not t.is_contiguous() for t in out)
    ):
        raise ValueError("Expected contiguous INT8 Q and FP32 NT descales on the query device")
    _qfa_pcp_prepare[(sum(programs),)](
        query,
        key,
        value,
        v_scale.contiguous(),
        out[0],
        out[1],
        addresses,
        slots,
        tokens,
        q_tokens,
        pages * block,
        rank,
        slots.stride(0),
        programs[0],
        programs[1],
        peers,
        q_heads,
        heads,
        width,
        8,
        block,
        pitch,
        query.stride(0),
        key.stride(0),
        value.stride(0),
    )
    return out
