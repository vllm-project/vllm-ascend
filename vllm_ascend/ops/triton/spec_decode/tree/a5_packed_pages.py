# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packed A5 scratch slots and logical ancestor visibility."""

from dataclasses import dataclass

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.worker.v2.spec_decode.tree.kv_layout import LaneLayout


@dataclass(frozen=True)
class A5PlaneScratch:
    req_pages: torch.Tensor
    req_lane_offsets: torch.Tensor
    req_pages_cpu: tuple[int, ...]
    req_lane_offsets_cpu: tuple[int, ...]
    lane_stride: int
    storage_block_size: int
    pages_used: int


def allocate_a5_scratch_plane(plan, cache, storage_block_size, scratch_base):
    layout = LaneLayout(storage_block_size, plan["width"])
    count = plan["n_req"]
    key = (storage_block_size, scratch_base)
    allocs = plan.setdefault("allocations", {})
    if scratch_base + layout.pages(count) > cache.shape[0]:
        raise ValueError("Tree scratch would exceed the physical cache")
    if key not in allocs:
        offsets = tuple(layout.address(i) for i in range(count))
        pages = tuple(scratch_base + p for p, _ in offsets)
        lanes = tuple(lane for _, lane in offsets)
        rows = torch.arange(count, dtype=torch.int32, device=cache.device) * layout.stride
        allocs[key] = A5PlaneScratch(
            rows // layout.rows + scratch_base,
            rows % layout.rows,
            pages,
            lanes,
            layout.stride,
            storage_block_size,
            layout.pages(count),
        )
    return allocs[key]


@triton.jit
def _build_a5_scratch_slots_kernel(
    ReqIds,
    Qsl,
    Starts,
    Depths,
    ReqPages,
    ReqLaneOffsets,
    ValidRows,
    FlatSlots,
    Coords2D,
    N,
    STORAGE_BS: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    req = tl.load(ReqIds + offs, mask=mask, other=0).to(tl.int64)
    q_begin = tl.load(Qsl + req, mask=mask, other=0).to(tl.int64)
    local_u = offs.to(tl.int64) - q_begin
    page = tl.load(ReqPages + req, mask=mask, other=0).to(tl.int64)
    lane_off = tl.load(ReqLaneOffsets + req, mask=mask, other=0).to(tl.int64)
    row = lane_off + local_u

    valid = mask & (tl.load(ValidRows + offs, mask, other=0) != 0)
    if RATIO == 2:
        start = tl.load(Starts + offs, mask=mask, other=0).to(tl.int64)
        depth = tl.load(Depths + offs, mask=mask, other=0).to(tl.int64)
        valid = valid & (((start + depth + 1) % 2) == 0)

    flat = tl.where(valid, page * STORAGE_BS + row, -1)
    p_out = tl.where(valid, page, -1).to(tl.int32)
    r_out = tl.where(valid, row, -1).to(tl.int32)
    tl.store(FlatSlots + offs, flat, mask=mask)
    tl.store(Coords2D + offs * 2, p_out, mask=mask)
    tl.store(Coords2D + offs * 2 + 1, r_out, mask=mask)


def build_a5_scratch_write_slots(
    plan: dict,
    alloc: A5PlaneScratch,
    ratio: int,
    *,
    flat_out: torch.Tensor | None = None,
    coords_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute flat int64 slots and [N,2] int32 coords for writing packed node rows."""
    n = plan["n"]
    device = plan["start"].device
    step_ratio = ratio if ratio in (1, 2) else 1
    if flat_out is None:
        flat_out = torch.empty((n,), dtype=torch.int64, device=device)
    if coords_out is None:
        coords_out = torch.empty((n, 2), dtype=torch.int32, device=device)
    if n:
        block = 256
        _build_a5_scratch_slots_kernel[(triton.cdiv(n, block),)](
            plan["req_ids"],
            plan["query_start_loc"],
            plan["start"],
            plan["depths"],
            alloc.req_pages,
            alloc.req_lane_offsets,
            plan["req_valid"],
            flat_out,
            coords_out,
            n,
            STORAGE_BS=alloc.storage_block_size,
            RATIO=step_ratio,
            BLOCK=block,
        )
    return flat_out, coords_out


def build_a5_verify_block_table(
    block_table: torch.Tensor,
    alloc: A5PlaneScratch,
    n_req: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [n_req, W + 1] block table with history pages in 0..W-1 and scratch page at W."""
    w = int(block_table.shape[1])
    if out is None:
        out = torch.empty((n_req, w + 1), dtype=torch.int32, device=block_table.device)
    out[:, :w].copy_(block_table[:n_req])
    out[:, w].copy_(alloc.req_pages)
    return out


@triton.jit
def _fixed_tail_rows_kernel(
    Starts,
    Depths,
    Ancestors,
    ReqIds,
    Qsl,
    ReqValid,
    Indices,
    Lengths,
    N,
    ANC_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    RATIO: tl.constexpr,
    SWA: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    LANE_STRIDE: tl.constexpr,
    LANES_PER_PAGE: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    node = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = node < N
    row = tl.where(live, node, 0)
    start = tl.load(Starts + row).to(tl.int32)
    depth = tl.load(Depths + row).to(tl.int32)
    req = tl.load(ReqIds + row).to(tl.int32)
    valid = live & (tl.load(ReqValid + row) != 0)
    root = tl.load(Qsl + req).to(tl.int32)
    base = TAIL_BASE + (req % LANES_PER_PAGE) * LANE_STRIDE - root
    end = start + depth + 1
    prefix = start
    if RATIO == 2:
        end = end >> 1
        prefix = start >> 1
    begin = tl.maximum(0, end - WIDTH) if SWA else tl.full((ROWS,), 0, tl.int32)
    lane = tl.arange(0, BLOCK)
    pos = begin[:, None] + lane[None, :]
    tree = valid[:, None] & (pos >= prefix[:, None]) & (pos < end[:, None])
    col = (pos + 1) * RATIO - 1 - start[:, None]
    src = row[:, None] * ANC_STRIDE + tl.where(tree, col, 0)
    flat = tl.load(Ancestors + src, tree, other=0).to(tl.int32)
    slot = tl.where(tree, base[:, None] + flat, pos)
    dst = row[:, None] * WIDTH + tl.where(lane < WIDTH, lane, 0)[None, :]
    tl.store(
        Indices + dst,
        tl.where(valid[:, None] & (pos < end[:, None]), slot, -1),
        live[:, None] & (lane[None, :] < WIDTH),
    )
    tl.store(Lengths + row, tl.where(valid, tl.minimum(end - begin, WIDTH), 0), live)


def build_a5_tree_ori_indices(
    plan: dict,
    table_width: int,
    lane_stride: int,
    *,
    storage_bs: int = 128,
    window_size: int = 128,
    indices_out: torch.Tensor | None = None,
    lengths_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build [T, 1, window_size] logical SWA indices + [T, 1] lengths for fixed-tail-column MLA."""
    n = plan["n"]
    device = plan["start"].device
    if indices_out is None:
        indices_out = torch.empty((n, 1, window_size), dtype=torch.int32, device=device)
    if lengths_out is None:
        lengths_out = torch.empty((n, 1), dtype=torch.int32, device=device)
    if n:
        block = triton.next_power_of_2(window_size)
        rows = 4 if block <= 128 else 2
        _fixed_tail_rows_kernel[(triton.cdiv(n, rows),)](
            plan["start"],
            plan["depths"],
            plan["ancestors"],
            plan["req_ids"],
            plan["query_start_loc"],
            plan["req_valid"],
            indices_out,
            lengths_out,
            n,
            ANC_STRIDE=plan["ancestors"].shape[1],
            WIDTH=window_size,
            RATIO=1,
            SWA=True,
            TAIL_BASE=int(table_width) * int(storage_bs),
            LANE_STRIDE=int(lane_stride),
            LANES_PER_PAGE=int(storage_bs) // int(lane_stride),
            ROWS=rows,
            BLOCK=block,
        )
    return indices_out, lengths_out
