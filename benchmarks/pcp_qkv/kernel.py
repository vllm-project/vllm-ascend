# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One launch with disjoint Q and KV programs and no inter-program waits."""

from vllm.triton_utils import tl, triton


@triton.jit
def _dynamic_rows(values):
    maximum = tl.max(tl.abs(values), axis=1)
    multiplier = tl.div_rn(127.0, tl.maximum(maximum, 1e-30))
    rounded = tl.extra.cann.libdevice.nearbyint(values * multiplier[:, None])
    return tl.maximum(-127.0, tl.minimum(127.0, rounded)).to(tl.int8), maximum * (1.0 / 127.0)


@triton.jit
def _push_tiles(
    first,
    k_ptr,
    v_ptr,
    v_scale_ptr,
    replicas_ptr,
    slots_ptr,
    tokens,
    WORKERS: tl.constexpr,
    PEERS: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PITCH: tl.constexpr,
):
    # Each program owns a distinct (tile, KV head) across all receivers.
    # Eight adjacent slots give one 256-byte store per 32-channel fragment.
    rows = tl.arange(0, ROWS)
    features = tl.arange(0, WIDTH)
    fragments = tl.arange(0, WIDTH // 32)
    span = tl.arange(0, ROWS * 32)
    for index in range(first, tokens // ROWS * HEADS, WORKERS):
        tile = index // HEADS
        head = index % HEADS
        source = ((tile * ROWS + rows[:, None]) * HEADS + head) * WIDTH + features[None, :]
        key, scale = _dynamic_rows(tl.load(k_ptr + source).to(tl.float32))
        value = tl.load(v_ptr + source).to(tl.float32)
        normalized = tl.div_rn(value, tl.load(v_scale_ptr + head))
        rounded = tl.extra.cann.libdevice.nearbyint(tl.maximum(-128.0, tl.minimum(127.0, normalized)))
        key_nz = tl.reshape(tl.permute(tl.reshape(key, (ROWS, WIDTH // 32, 32)), (1, 0, 2)), (WIDTH // 32, ROWS * 32))
        value_nz = tl.reshape(
            tl.permute(tl.reshape(rounded.to(tl.int8), (ROWS, WIDTH // 32, 32)), (1, 0, 2)),
            (WIDTH // 32, ROWS * 32),
        )

        for dest in tl.static_range(PEERS):
            slot = tl.load(slots_ptr + tile * PEERS + dest)
            base = tl.load(replicas_ptr + dest) + (slot // BLOCK).to(tl.int64) * PITCH
            k_page = base.to(tl.pointer_type(tl.int8))
            descale = (base + HEADS * WIDTH * BLOCK).to(tl.pointer_type(tl.float32))
            v_page = k_page + HEADS * (WIDTH + 4) * BLOCK
            pos = slot % BLOCK
            offset = head * WIDTH * BLOCK + pos * 32 + fragments[:, None] * (BLOCK * 32) + span[None, :]
            tl.store(k_page + offset, key_nz)
            tl.store(v_page + offset, value_nz)
            tl.store(descale + head * BLOCK + pos + rows, scale)


@triton.jit
def _prepare(
    q_ptr,
    k_ptr,
    v_ptr,
    v_scale_ptr,
    q8_ptr,
    q_scale_ptr,
    replicas_ptr,
    slots_ptr,
    tokens,
    Q_WORKERS: tl.constexpr,
    KV_WORKERS: tl.constexpr,
    PEERS: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PITCH: tl.constexpr,
):
    pid = tl.program_id(0)
    if Q_WORKERS > 0:
        if pid < Q_WORKERS:
            for index in range(pid, tokens // ROWS * Q_HEADS, Q_WORKERS):
                head = index % Q_HEADS
                token = index // Q_HEADS * ROWS + tl.arange(0, ROWS)
                offsets = (token[:, None] * Q_HEADS + head) * WIDTH + tl.arange(0, WIDTH)[None, :]
                quant, scale = _dynamic_rows(tl.load(q_ptr + offsets).to(tl.float32))
                tl.store(q8_ptr + offsets, quant)
                tl.store(q_scale_ptr + head * tokens + token, scale)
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
                KV_WORKERS,
                PEERS,
                KV_HEADS,
                WIDTH,
                ROWS,
                BLOCK,
                PITCH,
            )
