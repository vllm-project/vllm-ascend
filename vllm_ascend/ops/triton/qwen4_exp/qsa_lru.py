# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local LRU for native C8 QSA. Each resident slot holds one four-token group.

The queue is indexed by scheduler state, while all scratch arrays follow the
current request order. A queue entry packs (cold group + 1, physical slot).
Empty slots start at the front. Protect all hits before choosing victims, then
order the queue as untouched survivors, first-seen misses, and hits in old
order, following the ordinary LRU reference from vllm-ascend #26443.
"""

import torch
from vllm.triton_utils import tl, triton

from .qsa_layout import GBSA_RESIDUAL_TOKENS, MXFP8_HEAD_DIM
from .qsa_residency import _GROUPS, _PLANE, _SCALE, _validate_refill


@triton.jit
def _mark_kernel(
    indices,
    ids,
    starts,
    demand,
    owners,
    rows,
    row_stride,
    col_stride,
    id_stride,
    start,
    width,
    TOPK: tl.constexpr,
    COLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    first = tl.load(starts + req)
    stop = tl.minimum(tl.load(starts + req + 1), rows)
    i = tl.arange(0, BLOCK)
    row = first + i // COLS
    col = i % COLS
    live = (row >= 0) & (row < stop)
    owner = tl.load(ids + row * id_stride, live, -1)
    v = tl.load(indices + row * row_stride + col * col_stride, live, -1)
    # The final three columns are token indices, not group indices.
    group = tl.where(col < TOPK, v, v // 4) - start
    valid = live & (owner == req) & (v >= 0) & (group >= 0) & (group < width)
    tl.store(demand + req * BLOCK + i, tl.where(valid, group, -1))
    # Zero means unselected. Positive values identify the first MTP use.
    tl.atomic_max(owners + req * width + tl.where(valid, group, 0), BLOCK - i, mask=valid)


@triton.jit
def _probe_kernel(
    queue,
    states,
    active,
    owners,
    candidates,
    available,
    width,
    num_states,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    state = tl.load(states + req).to(tl.int32)
    persistent = tl.load(active + req) != 0
    tl.store(available + req, CAP)
    if (state >= 0) & (state < num_states):
        p = tl.arange(0, BLOCK)
        valid = p < CAP
        base = queue + state * CAP
        entry = tl.load(base + p, valid, 0)
        # An uninitialized row has one free slot for each queue position.
        entry = tl.where(entry == 0, p, entry)
        group = (entry >> 12) - 1
        selected = owners + req * width
        prev = tl.load(selected + tl.maximum(group, 0), valid & (group >= 0), 0)
        hit = valid & persistent & (prev > 0) & (group >= 0)
        hits = tl.cumsum(hit.to(tl.int32), 0)
        count = tl.sum(hit.to(tl.int32), 0)
        free = CAP - count
        tl.store(selected + tl.maximum(group, 0), -(entry & 4095) - 1, hit)
        tl.store(candidates + req * CAP + p - hits, entry, valid & ~hit)
        tl.store(base + free + hits - 1, entry, hit)
        tl.store(available + req, free)


@triton.jit
def _admit_kernel(
    queue,
    states,
    active,
    owners,
    demand,
    candidates,
    available,
    plan,
    counts,
    writers,
    width,
    pages,
    num_states,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    state = tl.load(states + req).to(tl.int32)
    live = (state >= 0) & (state < num_states)
    persistent = (tl.load(active + req) != 0) & live
    i = tl.arange(0, BLOCK)
    group = tl.load(demand + req * BLOCK + i)
    selected = owners + req * width
    address = selected + tl.maximum(group, 0)
    first = tl.load(address, group >= 0, 0)
    miss = (group >= 0) & (first == BLOCK - i)
    rank = tl.cumsum(miss.to(tl.int32), 0) - 1
    count = tl.sum(miss.to(tl.int32), 0)
    free = tl.load(available + req)
    admit = tl.minimum(free, count)
    # Extra misses use transient slots after CAP. They never evict a
    # protected group and are not retained across steps.
    old = candidates + req * CAP
    victim = tl.load(old + tl.maximum(rank, 0), persistent & miss & (rank < free), 0)
    slot = tl.where(rank < free, victim & 4095, CAP + rank - free)
    slot = tl.where(persistent, slot, group)
    tl.store(address, -slot - 1, miss)
    out = plan + req * BLOCK + tl.maximum(rank, 0)
    tl.store(out, group, miss)
    tl.store(out + tl.num_programs(0) * BLOCK, slot, miss)
    page = tl.where(miss, slot // 32, 0)
    tl.atomic_max(writers + req * pages + page, rank + 1, mask=miss)
    keep = free - admit
    base = queue + tl.maximum(state, 0) * CAP
    retained = tl.load(old + i + admit, persistent & (i < keep), 0)
    tl.store(base + i, retained, persistent & (i < keep))
    tl.store(base + keep + tl.maximum(rank, 0), ((group + 1) << 12) | slot, persistent & miss & (rank < free))
    tl.store(base + i, i, live & ~persistent & (i < CAP))
    tl.store(counts + req, count)
    tl.store(counts + tl.num_programs(0) + req, CAP - free)
    tl.store(counts + 2 * tl.num_programs(0) + req, tl.where(persistent, count - admit, 0))


@triton.jit
def _copy_kernel(
    host,
    device,
    src_pages,
    dst_pages,
    v_scale,
    plan,
    counts,
    writers,
    copied,
    host_stride,
    device_stride,
    src_stride,
    dst_stride,
    host_capacity,
    device_capacity,
    start,
    pages,
    PLANE: tl.constexpr,
    SCALE: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PARALLEL: tl.constexpr,
):
    lane = tl.program_id(0)
    req = tl.program_id(1)
    n = tl.num_programs(1)
    count = tl.load(counts + req)
    done = 0
    for j in range(lane, count, PARALLEL):
        group = tl.load(plan + req * BLOCK + j)
        slot = tl.load(plan + (req + n) * BLOCK + j)
        src = tl.load(src_pages + req * src_stride + start + group // 32)
        dst = tl.load(dst_pages + req * dst_stride + start + slot // 32)
        if (src > 0) & (src < host_capacity) & (dst > 0) & (dst < device_capacity):
            source = host + src.to(tl.int64) * host_stride
            target = device + dst.to(tl.int64) * device_stride
            x = tl.arange(0, PLANE // 32)
            y = tl.arange(0, SCALE // 32)
            src_kv = group % 32 * (PLANE // 32) + x
            dst_kv = slot % 32 * (PLANE // 32) + x
            src_k = 2 * PLANE + group % 32 * (SCALE // 32) + y
            dst_k = 2 * PLANE + slot % 32 * (SCALE // 32) + y
            tl.store(target + dst_kv, tl.load(source + src_kv))
            tl.store(target + PLANE + dst_kv, tl.load(source + PLANE + src_kv))
            tl.store(target + dst_k, tl.load(source + src_k))
            if tl.load(writers + req * pages + slot // 32) == j + 1:
                channels = tl.load(v_scale + tl.arange(0, DIM))
                pairs = tl.join(channels, channels).reshape(DIM * 2)
                base = (target + 2 * PLANE + SCALE).to(tl.pointer_type(tl.uint8))
                z = tl.arange(0, DIM * 2)
                tl.store(base + z, pairs)
                tl.store(base + DIM * 2 + z, pairs)
            done += 1
    tl.store(copied + req * PARALLEL + lane, done)


@triton.jit
def _stats_kernel(copied, counts, stats, n, PARALLEL: tl.constexpr, BYTES: tl.constexpr, BLOCK: tl.constexpr):
    done = 0
    for start in range(0, n * PARALLEL, BLOCK):
        pos = start + tl.arange(0, BLOCK)
        done += tl.sum(tl.load(copied + pos, pos < n * PARALLEL, 0), 0)
    miss = 0
    hit = 0
    overflow = 0
    for start in range(0, n, BLOCK):
        i = start + tl.arange(0, BLOCK)
        miss += tl.sum(tl.load(counts + i, i < n, 0), 0)
        hit += tl.sum(tl.load(counts + n + i, i < n, 0), 0)
        overflow += tl.sum(tl.load(counts + 2 * n + i, i < n, 0), 0)
    tl.store(stats, tl.load(stats) + done.to(tl.int64))
    tl.store(stats + 1, tl.load(stats + 1) + done.to(tl.int64) * BYTES)
    tl.store(stats + 3, tl.load(stats + 3) + (miss - done).to(tl.int64))
    tl.store(stats + 4, tl.load(stats + 4) + hit.to(tl.int64))
    tl.store(stats + 5, tl.load(stats + 5) + overflow.to(tl.int64))


def qsa_lru_refill(
    host, device, host_pages, device_pages, compact, req_ids, starts, states, active, start, end, queue, stats, v_scale
):
    """Return negative one-based physical group addresses indexed by logical group.

    Called only on local decode with at most three rows per request and a
    resident tail. Requests still writing cold KV retain identity addressing.
    The caller invalidates queues before prefill reuses any scratch lanes.
    """
    _validate_refill(host, device, host_pages, device_pages, start, end, stats[:4])
    plane = _PLANE // 2 if device.shape[-1] == 272 else _PLANE
    n, pages = host_pages.shape[0], end - start
    rows, cols = compact.shape
    capacity = queue.shape[1]
    width = pages * _GROUPS
    if (
        not 0 < n <= queue.shape[0]
        or rows > 3 * n
        or cols != 512 + GBSA_RESIDUAL_TOKENS
        or stats.shape != (6,)
        or v_scale.numel() != MXFP8_HEAD_DIM
        or req_ids.shape != (rows,)
        or starts.numel() < n + 1
        or min(states.numel(), active.numel()) < n
        or compact.dtype != torch.int32
        or queue.dtype != torch.int32
        or not queue.is_contiguous()
        or not 0 < capacity <= 2048
        or width < max(capacity, 3 * cols)
        or width >= 1 << 19
        or not all(t.device == device.device for t in (queue, compact, req_ids, starts, states, active, v_scale))
        or any(t.ndim != 1 or t.stride(0) != 1 for t in (starts, states, active))
        or not v_scale.is_contiguous()
    ):
        raise ValueError("Invalid C8 local LRU geometry")
    block = triton.next_power_of_2(3 * cols)
    # A full decode batch already supplies inter-request parallelism. Avoid
    # launching mostly empty lanes and reducing one counter per idle lane.
    parallel = 32 if n >= 32 else 64
    # Both election tables have the same lifetime. Clear them in one graph
    # operation and keep separate, contiguous row strides for the kernels.
    election = compact.new_zeros((n * (width + pages),))
    owners = election[: n * width].view(n, width)
    writers = election[n * width :].view(n, pages)
    demand = compact.new_empty((n, block))
    candidates = compact.new_empty((n, capacity))
    available = compact.new_empty((n,))
    counts = compact.new_empty((3, n))
    plan = compact.new_empty((2, n, block))
    copied = compact.new_empty((n, parallel))
    _mark_kernel[(n,)](
        compact,
        req_ids,
        starts,
        demand,
        owners,
        rows,
        *compact.stride(),
        req_ids.stride(0),
        start * _GROUPS,
        width,
        TOPK=cols - GBSA_RESIDUAL_TOKENS,
        COLS=cols,
        BLOCK=block,
    )
    _probe_kernel[(n,)](
        queue,
        states,
        active,
        owners,
        candidates,
        available,
        width,
        queue.shape[0],
        CAP=capacity,
        BLOCK=triton.next_power_of_2(capacity),
    )
    _admit_kernel[(n,)](
        queue,
        states,
        active,
        owners,
        demand,
        candidates,
        available,
        plan,
        counts,
        writers,
        width,
        pages,
        queue.shape[0],
        CAP=capacity,
        BLOCK=block,
    )
    _copy_kernel[(parallel, n)](
        host.view(torch.int32),
        device.view(torch.int32),
        host_pages,
        device_pages,
        v_scale.view(torch.uint8),
        plan,
        counts,
        writers,
        copied,
        host.stride(0) // 4,
        device.stride(0) // 4,
        host_pages.stride(0),
        device_pages.stride(0),
        host.shape[0],
        device.shape[0],
        start,
        pages,
        PLANE=plane // 4,
        SCALE=_SCALE // 4,
        DIM=MXFP8_HEAD_DIM,
        BLOCK=block,
        PARALLEL=parallel,
        multibuffer=False,
    )
    _stats_kernel[(1,)](copied, counts, stats, n, PARALLEL=parallel, BYTES=(2 * plane + _SCALE) // _GROUPS, BLOCK=512)
    return owners
