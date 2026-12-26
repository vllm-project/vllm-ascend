# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local LRU for native C8/C4 QSA. Each resident slot holds one four-token group.

The queue is indexed by scheduler state, while all scratch arrays follow the
current request order. A queue entry packs (cold group + 1, physical slot).
Empty slots start at the front. Protect all hits before choosing victims, then
order the queue as untouched survivors, first-seen misses, and hits in old
order, following the ordinary LRU reference from vllm-ascend #26443.
"""

import torch
from vllm.triton_utils import tl, triton

from .qsa_layout import (
    GBSA_DECODE_GROUPS,
    GBSA_GROUPS_PER_PAGE,
    GBSA_RESIDUAL_TOKENS,
    LRU_GROUP_LIMIT,
    LRU_MAX_GROUPS,
    LRU_MAX_ROWS,
    LRU_SLOT_BITS,
    LRU_STATS_SIZE,
    MXFP8_HEAD_DIM,
    REFILL_STATS_SIZE,
)
from .qsa_mx_store import store_mx_v_scale
from .qsa_residency import _SCALE_BYTES, _WORD_BYTES, _validate_refill

# Long batches supply inter-request parallelism, short batches use more
# lanes per request to hide the latency of mapped host reads.
_LARGE_BATCH_REQUESTS = 32
_LARGE_BATCH_LANES = 32
_SMALL_BATCH_LANES = 64
_STATS_BLOCK = 512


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
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    first = tl.load(starts + req)
    stop = tl.minimum(tl.load(starts + req + 1), rows)
    i = tl.arange(0, BLOCK)
    # GBSA remaps only complete groups. Its last three LI-v2 columns
    # describe implicit residual tokens in the current group. These are
    # already resident in the tail or in the restored and updated write
    # page for requests still inside the cold interval. Keep the original
    # row stride so no row's residuals displace a later row's selections.
    row = first + i // TOPK
    col = i % TOPK
    live = (row >= 0) & (row < stop)
    owner = tl.load(ids + row * id_stride, live, -1)
    v = tl.load(indices + row * row_stride + col * col_stride, live, -1)
    group = v - start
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
    dst_pages,
    dst_stride,
    device_capacity,
    start,
    width,
    num_states,
    GROUPS: tl.constexpr,
    CAP: tl.constexpr,
    SLOT_BITS: tl.constexpr,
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
        group = (entry >> SLOT_BITS) - 1
        selected = owners + req * width
        tag = valid & (entry > 0) & (group >= 0) & (group < width)
        prev = tl.load(selected + tl.where(tag, group, 0), tag, 0)
        hit = persistent & (prev > 0)
        # A lost destination cannot be a hit. Retry from Host, keeping
        # the old queue entry free even if a different victim is chosen.
        slot = entry & ((1 << SLOT_BITS) - 1)
        dst = tl.load(dst_pages + req * dst_stride + start + slot // GROUPS, hit, 0)
        lost = hit & ((dst <= 0) | (dst >= device_capacity))
        entry = tl.where(lost, slot - (1 << SLOT_BITS), entry)
        hit = hit & ~lost
        hits = tl.cumsum(hit.to(tl.int32), 0)
        count = tl.sum(hit.to(tl.int32), 0)
        free = CAP - count
        tl.store(selected + tl.maximum(group, 0), -slot - 1, hit)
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
    GROUPS: tl.constexpr,
    CAP: tl.constexpr,
    SLOT_BITS: tl.constexpr,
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
    slot = tl.where(rank < free, victim & ((1 << SLOT_BITS) - 1), CAP + rank - free)
    slot = tl.where(persistent, slot, group)
    tl.store(address, -slot - 1, miss)
    out = plan + req * BLOCK + tl.maximum(rank, 0)
    tl.store(out, group, miss)
    tl.store(out + tl.num_programs(0) * BLOCK, slot, miss)
    page = tl.where(miss, slot // GROUPS, 0)
    tl.atomic_max(writers + req * pages + page, rank + 1, mask=miss)
    keep = free - admit
    base = queue + tl.maximum(state, 0) * CAP
    retained = tl.load(old + i + admit, persistent & (i < keep), 0)
    tl.store(base + i, retained, persistent & (i < keep))
    tl.store(base + keep + tl.maximum(rank, 0), ((group + 1) << SLOT_BITS) | slot, persistent & miss & (rank < free))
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
    owners,
    queue,
    states,
    active,
    available,
    num_states,
    host_stride,
    device_stride,
    src_stride,
    dst_stride,
    host_capacity,
    device_capacity,
    start,
    pages,
    GROUPS: tl.constexpr,
    CAP: tl.constexpr,
    SLOT_BITS: tl.constexpr,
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
        src = tl.load(src_pages + req * src_stride + start + group // GROUPS)
        dst = tl.load(dst_pages + req * dst_stride + start + slot // GROUPS)
        valid_dst = (dst > 0) & (dst < device_capacity)
        target = device + dst.to(tl.int64) * device_stride
        if (src > 0) & (src < host_capacity) & valid_dst:
            source = host + src.to(tl.int64) * host_stride
            x = tl.arange(0, PLANE // GROUPS)
            y = tl.arange(0, SCALE // GROUPS)
            src_kv = group % GROUPS * (PLANE // GROUPS) + x
            dst_kv = slot % GROUPS * (PLANE // GROUPS) + x
            src_k = 2 * PLANE + group % GROUPS * (SCALE // GROUPS) + y
            dst_k = 2 * PLANE + slot % GROUPS * (SCALE // GROUPS) + y
            tl.store(target + dst_kv, tl.load(source + src_kv))
            tl.store(target + PLANE + dst_kv, tl.load(source + PLANE + src_kv))
            tl.store(target + dst_k, tl.load(source + src_k))
            done += 1
        else:
            # A failed copy must never turn into a hit on replay. The
            # admitted prefix occupies [free - admit, free) in the queue.
            # Preserve the victim's physical slot even when it is zero
            # (a literal zero would be reinitialized to the queue index).
            # Zero means identity. A positive owner invalidates the GBSA row
            # until the connector rejects this step's output.
            tl.store(owners + req * pages * GROUPS + group, 1)
            state = tl.load(states + req).to(tl.int32)
            free = tl.load(available + req)
            if (tl.load(active + req) != 0) & (state >= 0) & (state < num_states) & (j < free):
                entry = state * CAP + tl.maximum(free - count, 0) + j
                tl.store(queue + entry, slot - (1 << SLOT_BITS))
        # Other groups on this destination page may have succeeded even
        # if the elected writer's source page was missing.
        if valid_dst & (tl.load(writers + req * pages + slot // GROUPS) == j + 1):
            base = (target + 2 * PLANE + SCALE).to(tl.pointer_type(tl.uint8))
            store_mx_v_scale(v_scale, base, 0, DIM, 1, False)
    tl.store(copied + req * PARALLEL + lane, done)


@triton.jit
def _stats_kernel(copied, counts, stats, failed, n, PARALLEL: tl.constexpr, BYTES: tl.constexpr, BLOCK: tl.constexpr):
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
    # Sticky across layers and microbatches, cleared once before each forward.
    if miss != done:
        tl.store(failed, 1)


def qsa_lru_refill(
    host,
    device,
    host_pages,
    device_pages,
    compact,
    req_ids,
    starts,
    states,
    active,
    start,
    end,
    queue,
    stats,
    v_scale,
    failed,
):
    """Return negative one-based physical group addresses indexed by logical group.

    Called only on pure decode with at most four rows per request and a
    resident tail. Requests still writing cold KV retain identity addressing.
    Zero is an inactive identity mapping. A positive entry indicates a
    failed refill. The caller must reject the step if the shared device
    flag `failed` is set and invalidate queues before prefill reuses them.
    """
    plane = _validate_refill(host, device, host_pages, device_pages, start, end, stats[:REFILL_STATS_SIZE])
    n, pages = host_pages.shape[0], end - start
    rows, cols = compact.shape
    capacity = queue.shape[1]
    width = pages * GBSA_GROUPS_PER_PAGE
    if (
        not 0 < n <= queue.shape[0]
        or rows > LRU_MAX_ROWS * n
        or cols != GBSA_DECODE_GROUPS + GBSA_RESIDUAL_TOKENS
        or stats.shape != (LRU_STATS_SIZE,)
        or failed.numel() != 1
        or failed.dtype != torch.int32
        or failed.device != device.device
        or v_scale.numel() != MXFP8_HEAD_DIM
        or v_scale.element_size() != 1
        or req_ids.shape != (rows,)
        or starts.numel() < n + 1
        or min(states.numel(), active.numel()) < n
        or compact.dtype != torch.int32
        or queue.dtype != torch.int32
        or not queue.is_contiguous()
        or not 0 < capacity <= LRU_MAX_GROUPS
        or width < max(capacity, min(rows, LRU_MAX_ROWS) * GBSA_DECODE_GROUPS)
        or width >= LRU_GROUP_LIMIT
        or not all(t.device == device.device for t in (queue, compact, req_ids, starts, states, active, v_scale))
        or any(t.ndim != 1 or t.stride(0) != 1 for t in (starts, states, active))
        or not v_scale.is_contiguous()
    ):
        raise ValueError("Invalid QSA local LRU geometry")
    block = LRU_MAX_GROUPS
    parallel = _LARGE_BATCH_LANES if n >= _LARGE_BATCH_REQUESTS else _SMALL_BATCH_LANES
    # Both election tables have the same lifetime. Clear them in one graph
    # operation and keep separate, contiguous row strides for the kernels.
    election = compact.new_zeros((n * (width + pages),))
    owners = election[: n * width].view(n, width)
    writers = election[n * width :].view(n, pages)
    demand = compact.new_empty((n, block))
    candidates = compact.new_empty((n, capacity))
    available = compact.new_empty((n,))
    counts = compact.new_empty((3, n))  # Misses, hits, transient overflows.
    plan = compact.new_empty((2, n, block))  # Source groups and destination slots.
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
        start * GBSA_GROUPS_PER_PAGE,
        width,
        TOPK=GBSA_DECODE_GROUPS,
        BLOCK=block,
    )
    _probe_kernel[(n,)](
        queue,
        states,
        active,
        owners,
        candidates,
        available,
        device_pages,
        device_pages.stride(0),
        device.shape[0],
        start,
        width,
        queue.shape[0],
        GROUPS=GBSA_GROUPS_PER_PAGE,
        CAP=capacity,
        SLOT_BITS=LRU_SLOT_BITS,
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
        GROUPS=GBSA_GROUPS_PER_PAGE,
        CAP=capacity,
        SLOT_BITS=LRU_SLOT_BITS,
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
        owners,
        queue,
        states,
        active,
        available,
        queue.shape[0],
        host.stride(0) // _WORD_BYTES,
        device.stride(0) // _WORD_BYTES,
        host_pages.stride(0),
        device_pages.stride(0),
        host.shape[0],
        device.shape[0],
        start,
        pages,
        GROUPS=GBSA_GROUPS_PER_PAGE,
        CAP=capacity,
        SLOT_BITS=LRU_SLOT_BITS,
        PLANE=plane // _WORD_BYTES,
        SCALE=_SCALE_BYTES // _WORD_BYTES,
        DIM=MXFP8_HEAD_DIM,
        BLOCK=block,
        PARALLEL=parallel,
        multibuffer=False,
    )
    _stats_kernel[(1,)](
        copied,
        counts,
        stats,
        failed,
        n,
        PARALLEL=parallel,
        BYTES=(2 * plane + _SCALE_BYTES) // GBSA_GROUPS_PER_PAGE,
        BLOCK=_STATS_BLOCK,
    )
    return owners
