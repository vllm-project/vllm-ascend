# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refill native MXFP8 and MXFP4 GBSA pages from a registered, NPU-visible Host pool."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_GROUPS_PER_PAGE,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MX_C4_ROW_BYTES,
    MX_C8_ROW_BYTES,
    MX_GROUP_SIZE,
    MXFP4_VALUES_PER_BYTE,
    MXFP8_HEAD_DIM,
    REFILL_STATS_SIZE,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_mx_store import store_mx_v_scale

# Page copies are addressed in int32 words. A group reads both payloads
# and the dynamic K scales. The static V scales are restored on the device.
_WORD_BYTES = torch.int32.itemsize
_PLANE_BYTES = GBSA_PAGE_SIZE * MXFP8_HEAD_DIM
_SCALE_BYTES = _PLANE_BYTES // MX_GROUP_SIZE
_MAX_GROUP_LANES = 16
_MAX_PAGE_PROGRAMS = 1024
_STATS_BLOCK = 1024


@triton.jit
def _plan_groups(
    compact_ptr,
    req_ids_ptr,
    owners_ptr,
    plan_ptr,
    counts_ptr,
    requests,
    row_stride,
    col_stride,
    req_stride,
    start,
    width,
    GROUPS: tl.constexpr,
    RATIO: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(req_ids_ptr + row * req_stride)
    col = tl.arange(0, BLOCK)
    entries = tl.load(compact_ptr + row * row_stride + col * col_stride, col < TOPK + RATIO - 1, -1)
    # LI-v2 appends up to three logical token indices after its complete groups.
    group = tl.where(col < TOPK, entries, entries // RATIO) - start * GROUPS
    valid = (req >= 0) & (req < requests) & (entries >= 0) & (group >= 0) & (group < width * GROUPS)
    count = tl.sum(valid.to(tl.int32), 0)
    tl.store(counts_ptr + row, count)
    if count > 0:
        rank = tl.cumsum(valid.to(tl.int32), 0)
        owner = row * BLOCK + rank
        tl.store(plan_ptr + owner - 1, group, valid)
        # Elect one writer per group across all MTP rows. The last such writer
        # for a page also restores its static V scales exactly once.
        base = owners_ptr + req.to(tl.int32) * width * (GROUPS + 1)
        safe_group = tl.where(valid, group, 0)
        tl.atomic_max(base + safe_group, owner, mask=valid)
        tl.atomic_max(base + width * GROUPS + safe_group // GROUPS, owner, mask=valid)


@triton.jit
def _refill_groups(
    host_ptr,
    device_ptr,
    host_pages_ptr,
    device_pages_ptr,
    req_ids_ptr,
    v_scale_ptr,
    owners_ptr,
    plan_ptr,
    counts_ptr,
    copied_ptr,
    failed_requests_ptr,
    failed_ptr,
    host_stride,
    device_stride,
    host_table_stride,
    device_table_stride,
    req_stride,
    host_capacity,
    device_capacity,
    start,
    width,
    GROUPS: tl.constexpr,
    PLANE_WORDS: tl.constexpr,
    SCALE_WORDS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    PARALLEL: tl.constexpr,
):
    lane = tl.program_id(0)
    row = tl.program_id(1)
    req = tl.load(req_ids_ptr + row * req_stride).to(tl.int32)
    count = tl.load(counts_ptr + row)
    base = owners_ptr + req * width * (GROUPS + 1)
    copied = 0
    missing = 0
    for i in range(lane, count, PARALLEL):
        idx = row * BLOCK + i
        group = tl.load(plan_ptr + idx)
        if tl.load(base + group) == idx + 1:
            page = group // GROUPS
            src = tl.load(host_pages_ptr + req * host_table_stride + start + page)
            dst = tl.load(device_pages_ptr + req * device_table_stride + start + page)
            if (src > 0) & (src < host_capacity) & (dst > 0) & (dst < device_capacity):
                # The HMA page stride can exceed the layer's byte count.
                # Widen before multiplication even when the page IDs fit int32.
                source = host_ptr + src.to(tl.int64) * host_stride
                target = device_ptr + dst.to(tl.int64) * device_stride
                offset = group % GROUPS
                kv = offset * (PLANE_WORDS // GROUPS) + tl.arange(0, PLANE_WORDS // GROUPS)
                scales = 2 * PLANE_WORDS + offset * (SCALE_WORDS // GROUPS) + tl.arange(0, SCALE_WORDS // GROUPS)
                tl.store(target + kv, tl.load(source + kv))
                tl.store(target + PLANE_WORDS + kv, tl.load(source + PLANE_WORDS + kv))
                tl.store(target + scales, tl.load(source + scales))
                if tl.load(base + width * GROUPS + page) == idx + 1:
                    v_scale = (target + 2 * PLANE_WORDS + SCALE_WORDS).to(tl.pointer_type(tl.uint8))
                    store_mx_v_scale(v_scale_ptr, v_scale, 0, HEAD_DIM, 1, False)
                copied += 1
            else:
                # A selected group is required, even if its page table has
                # -1. Count once per request/group after MTP deduplication.
                missing += 1
    if missing > 0:
        # One writer may represent several MTP queries. Invalidate their
        # shared request, including its implicit tail, and latch the step.
        tl.atomic_max(failed_requests_ptr + req, 1)
        tl.atomic_max(failed_ptr, 1)
    index = row * PARALLEL + lane
    tl.store(copied_ptr + index, copied)
    tl.store(copied_ptr + tl.num_programs(1) * PARALLEL + index, missing)


@triton.jit
def _refill_pages(
    host_ptr,
    device_ptr,
    host_pages_ptr,
    device_pages_ptr,
    copied_ptr,
    host_stride,
    device_stride,
    host_table_stride,
    device_table_stride,
    host_capacity,
    device_capacity,
    start,
    width,
    num_pages,
    PLANE_WORDS: tl.constexpr,
    SCALE_WORDS: tl.constexpr,
):
    copied = 0
    missing = 0
    for i in range(tl.program_id(0), num_pages, tl.num_programs(0)):
        row = i // width
        page = start + i % width
        src = tl.load(host_pages_ptr + row * host_table_stride + page)
        dst = tl.load(device_pages_ptr + row * device_table_stride + page)
        if (src >= 0) & (src < host_capacity) & (dst >= 0) & (dst < device_capacity):
            source = host_ptr + src.to(tl.int64) * host_stride
            target = device_ptr + dst.to(tl.int64) * device_stride
            offsets = tl.arange(0, PLANE_WORDS)
            scales = 2 * PLANE_WORDS + tl.arange(0, SCALE_WORDS * 2)
            tl.store(target + offsets, tl.load(source + offsets))
            tl.store(target + PLANE_WORDS + offsets, tl.load(source + PLANE_WORDS + offsets))
            tl.store(target + scales, tl.load(source + scales))
            copied += 1
        elif (src != -1) & (dst != -1):
            # Prefill masks whole pages outside the current chunk with -1.
            missing += 1
    tl.store(copied_ptr + tl.program_id(0), copied)
    tl.store(copied_ptr + tl.num_programs(0) + tl.program_id(0), missing)


@triton.jit
def _record_refills(copied_ptr, stats_ptr, count, GROUPS: tl.constexpr, BYTES: tl.constexpr, BLOCK: tl.constexpr):
    total = 0
    missing = 0
    for i in range(0, count, BLOCK):
        offset = i + tl.arange(0, BLOCK)
        total += tl.sum(tl.load(copied_ptr + offset, offset < count, 0), 0)
        missing += tl.sum(tl.load(copied_ptr + count + offset, offset < count, 0), 0)
    tl.store(stats_ptr + 3, tl.load(stats_ptr + 3) + missing.to(tl.int64))
    if GROUPS:
        tl.store(stats_ptr, tl.load(stats_ptr) + total.to(tl.int64) * GROUPS)
        tl.store(stats_ptr + 1, tl.load(stats_ptr + 1) + total.to(tl.int64) * BYTES)
    else:
        tl.store(stats_ptr + 2, tl.load(stats_ptr + 2) + total.to(tl.int64) * BYTES)


def _validate_refill(host, device, host_pages, device_pages, start, end, stats) -> int:
    """Validate the shared page ABI and return the byte size of a K or V plane."""
    width = device.shape[-1]
    if width not in (MX_C4_ROW_BYTES, MX_C8_ROW_BYTES):
        raise ValueError("Expected native MXFP4 or MXFP8 pages")
    for cache in (host, device):
        if (
            cache.dtype != torch.uint8
            or cache.ndim != 3
            or cache.shape[1:] != (GBSA_PAGE_SIZE, width)
            or cache.stride()[1:] != (width, 1)
            or cache.stride(0) < GBSA_PAGE_SIZE * width
            or cache.stride(0) % _WORD_BYTES
            or cache.storage_offset() % _WORD_BYTES
        ):
            raise ValueError("Expected native MX byte pages with matching contiguous interiors")
    if (
        host_pages.ndim != 2
        or host_pages.shape != device_pages.shape
        or any(t.dtype != torch.int32 or t.stride(1) != 1 for t in (host_pages, device_pages))
        or not 0 <= start <= end <= host_pages.shape[1]
    ):
        raise ValueError("Expected matching request page tables covering the cold range")
    if stats.shape != (REFILL_STATS_SIZE,) or stats.dtype != torch.int64 or not stats.is_contiguous():
        raise ValueError("Expected four contiguous int64 HiSparse counters")
    if device.device.type != "npu" or any(t.device != device.device for t in (host, host_pages, device_pages, stats)):
        raise ValueError("The mapped Host view and refill buffers must use the same NPU")
    return _PLANE_BYTES // MXFP4_VALUES_PER_BYTE if width == MX_C4_ROW_BYTES else _PLANE_BYTES


def qsa_refill_groups(
    host: torch.Tensor,
    device: torch.Tensor,
    host_pages: torch.Tensor,
    device_pages: torch.Tensor,
    compact: torch.Tensor,
    req_ids: torch.Tensor,
    start: int,
    end: int,
    stats: torch.Tensor,
    v_scale: torch.Tensor,
    failed: torch.Tensor,
) -> torch.Tensor:
    """Refill once per request and selected four-token group in [start, end).

    Return a mask of requests with a selected group missing either positive
    physical page ID. Latch any such miss in the shared step flag `failed`.
    The caller owns the Host registration through replay and serializes
    updates to stats on the execution stream.
    """
    plane = _validate_refill(host, device, host_pages, device_pages, start, end, stats)
    if (
        compact.ndim != 2
        or compact.shape[1] <= GBSA_RESIDUAL_TOKENS
        or compact.dtype != torch.int32
        or req_ids.shape != (compact.shape[0],)
        or req_ids.dtype not in (torch.int32, torch.int64)
        or v_scale.numel() != MXFP8_HEAD_DIM
        or v_scale.element_size() != 1
        or not v_scale.is_contiguous()
        or failed.numel() != 1
        or failed.dtype != torch.int32
        or any(t.device != device.device for t in (compact, req_ids, v_scale, failed))
    ):
        raise ValueError(
            "Expected LI-v2 indices, matching request IDs, one byte per V channel and an int32 failure flag"
        )
    requests = host_pages.shape[0]
    rows, columns = compact.shape
    width = end - start
    failed_requests = compact.new_zeros((requests,))
    if not rows or not width or not requests:
        return failed_requests.bool()
    block = triton.next_power_of_2(columns)
    parallel = min(_MAX_GROUP_LANES, block)
    owners = compact.new_zeros((requests, width, GBSA_GROUPS_PER_PAGE + 1))
    plan = compact.new_empty((rows, block))
    counts = compact.new_empty((rows,))
    copied = compact.new_empty((2, rows * parallel))
    _plan_groups[(rows,)](
        compact,
        req_ids,
        owners,
        plan,
        counts,
        requests,
        *compact.stride(),
        req_ids.stride(0),
        start,
        width,
        GROUPS=GBSA_GROUPS_PER_PAGE,
        RATIO=GBSA_COMPRESS_RATIO,
        TOPK=columns - GBSA_RESIDUAL_TOKENS,
        BLOCK=block,
    )
    _refill_groups[(parallel, rows)](
        host.view(torch.int32),
        device.view(torch.int32),
        host_pages,
        device_pages,
        req_ids,
        v_scale.view(torch.uint8),
        owners,
        plan,
        counts,
        copied,
        failed_requests,
        failed,
        host.stride(0) // _WORD_BYTES,
        device.stride(0) // _WORD_BYTES,
        host_pages.stride(0),
        device_pages.stride(0),
        req_ids.stride(0),
        host.shape[0],
        device.shape[0],
        start,
        width,
        GROUPS=GBSA_GROUPS_PER_PAGE,
        PLANE_WORDS=plane // _WORD_BYTES,
        SCALE_WORDS=_SCALE_BYTES // _WORD_BYTES,
        HEAD_DIM=MXFP8_HEAD_DIM,
        BLOCK=block,
        PARALLEL=parallel,
        multibuffer=False,
    )
    _record_refills[(1,)](
        copied,
        stats,
        copied.shape[1],
        GROUPS=1,
        BYTES=(2 * plane + _SCALE_BYTES) // GBSA_GROUPS_PER_PAGE,
        BLOCK=_STATS_BLOCK,
    )
    return failed_requests.bool()


def qsa_refill_pages(
    host: torch.Tensor,
    device: torch.Tensor,
    host_pages: torch.Tensor,
    device_pages: torch.Tensor,
    start: int,
    end: int,
    stats: torch.Tensor,
    *,
    offload: bool = False,
) -> None:
    """Move four native planes per valid prefill page. offload=True copies device to Host."""
    plane = _validate_refill(host, device, host_pages, device_pages, start, end, stats)
    width = end - start
    pages = host_pages.shape[0] * width
    if not pages:
        return
    if offload:
        host, device = device, host
        host_pages, device_pages = device_pages, host_pages
    programs = min(pages, _MAX_PAGE_PROGRAMS)
    copied = host_pages.new_empty((2, programs))
    _refill_pages[(programs,)](
        host.view(torch.int32),
        device.view(torch.int32),
        host_pages,
        device_pages,
        copied,
        host.stride(0) // _WORD_BYTES,
        device.stride(0) // _WORD_BYTES,
        host_pages.stride(0),
        device_pages.stride(0),
        host.shape[0],
        device.shape[0],
        start,
        width,
        pages,
        PLANE_WORDS=plane // _WORD_BYTES,
        SCALE_WORDS=_SCALE_BYTES // _WORD_BYTES,
        multibuffer=False,
    )
    _record_refills[(1,)](
        copied,
        stats,
        copied.shape[1],
        GROUPS=0 if offload else GBSA_GROUPS_PER_PAGE,
        BYTES=2 * (plane + _SCALE_BYTES),
        BLOCK=_STATS_BLOCK,
    )
