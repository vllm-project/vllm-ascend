#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Fuse ragged row packing and inverse mapping for native SFA slot order.

Supports the CUTOFF_BIT (1 << 30) encoding from ordered QLI V2 and BF16 ordered
indexers: strips bit 30 when packing ascending keys for EchoPlan, while building
a two-run inverse permutation (strong tokens first, then cutoff-tie tokens) so
SFA receives slots in the exact native indexer column order.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

CUTOFF_MASK = 0x3FFFFFFF
CUTOFF_BIT = 0x40000000


if HAS_TRITON:

    @triton.jit
    def _pack(
        ids,
        owners,
        ends,
        visible,
        pages,
        encoded,
        packed,
        inverse,
        floor,
        rows: tl.constexpr,
        width: tl.constexpr,
        block: tl.constexpr,
        page_columns: tl.constexpr,
        page_stride: tl.constexpr,
        page_step: tl.constexpr,
        host_blocks: tl.constexpr,
        padding: tl.constexpr,
        K: tl.constexpr,
        direct: tl.constexpr,
        capacity: tl.constexpr,
    ):
        group = tl.program_id(0)
        request = group // width
        start = tl.load(ends + request - 1, mask=request > 0, other=0)
        end = tl.load(ends + request)
        row = start + group % width
        has_row = (row >= 0) & (row < rows) & (row < end) & (end - start <= width)
        real = (tl.load(ids + request) != 0) & has_row
        real &= tl.load(owners + row, mask=has_row, other=-1) == request
        limit = tl.load(visible + row, mask=real, other=0)
        col = tl.arange(0, K)
        value = tl.load(encoded + row * K + col, mask=real, other=-1)
        pos = value & 0x3FFFFFFF
        page = pos // block
        keep = (value >= 0) & (pos < limit) & (pos < padding - 1) & (page < page_columns)
        physical = tl.load(pages + request * page_stride + page * page_step, mask=keep, other=-1)
        keep &= (physical >= 0) & (physical < host_blocks)
        valid = keep
        if direct:
            recent = keep & (pos >= tl.load(floor + request))
            keep = keep & ~recent
        count = tl.cumsum(keep.to(tl.int32), 0)
        packed_col = tl.where(keep, count - 1, tl.sum(keep.to(tl.int32), 0) + col - count)
        tl.store(packed + group * K + packed_col, tl.where(keep, pos, padding))
        # Restore the indexer's original column even when a page was masked.
        strong = (value >= 0) & (value < 0x40000000)
        prefix = tl.cumsum(strong.to(tl.int32), 0)
        native_col = tl.where(strong, prefix - 1, tl.sum(strong.to(tl.int32), 0) + col - prefix)
        lookup = tl.where(keep, packed_col, -1)
        if direct:
            stable = limit - 1 - (row - start)
            bank_slot = capacity + block + start + pos - stable
            recent_slot = tl.where(pos >= stable, bank_slot, capacity + pos % block)
            lookup = tl.where(valid & recent, -2 - recent_slot, lookup)
        tl.store(inverse + group * K + native_col, lookup)

    @triton.jit
    def _restore(
        slots,
        inverse,
        owners,
        ends,
        out,
        batch: tl.constexpr,
        width: tl.constexpr,
        K: tl.constexpr,
    ):
        row = tl.program_id(0)
        request = tl.load(owners + row)
        valid = (request >= 0) & (request < batch)
        start = tl.load(ends + request - 1, mask=valid & (request > 0), other=0)
        end = tl.load(ends + request, mask=valid, other=0)
        group = request * width + row - start
        valid &= (row >= start) & (row < end) & (end - start <= width)
        col = tl.arange(0, K)
        src = tl.load(inverse + group * K + col, mask=valid, other=-1)
        slot = tl.load(slots + group * K + src, mask=src >= 0, other=0)
        tl.store(out + row * K + col, tl.where(src < -1, -2 - src, slot - 1))


def pack_rows_reference(
    encoded: torch.Tensor,
    ids: torch.Tensor,
    owners: torch.Tensor,
    ends: torch.Tensor,
    visible: torch.Tensor,
    pages: torch.Tensor,
    width: int,
    block: int,
    host_blocks: int,
    padding: int,
    *,
    recent_floor: torch.Tensor | None = None,
    capacity: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference for ``pack_rows`` (CPU/UT & non-Triton fallback)."""
    rows, k = encoded.shape
    batch = ids.numel()
    groups = batch * width
    device = encoded.device
    packed = torch.full((groups, k), padding, dtype=encoded.dtype, device=device)
    inverse = torch.full((groups, k), -1, dtype=encoded.dtype, device=device)
    col = torch.arange(k, dtype=torch.int64, device=device)
    for g in range(groups):
        req = g // width
        start = int(ends[req - 1].item()) if req > 0 else 0
        end = int(ends[req].item())
        row = start + (g % width)
        has_row = 0 <= row < rows and row < end and (end - start) <= width
        real = bool(ids[req].item() != 0) and has_row and int(owners[row].item()) == req
        if not real:
            continue
        limit = int(visible[row].item())
        value = encoded[row]
        pos = value.bitwise_and(CUTOFF_MASK)
        page = pos.div(block, rounding_mode="floor")
        safe_page = page.clamp(0, max(pages.size(1) - 1, 0))
        physical = pages[req, safe_page]
        keep = (
            (value >= 0)
            & (pos < limit)
            & (pos < padding - 1)
            & (page < pages.size(1))
            & (physical >= 0)
            & (physical < host_blocks)
        )
        valid = keep
        if recent_floor is not None:
            recent = keep & (pos >= int(recent_floor[req].item()))
            keep = keep & ~recent
        else:
            recent = torch.zeros_like(keep)
        count = keep.to(torch.int64).cumsum(0)
        total_keep = int(count[-1].item()) if k > 0 else 0
        packed_col = torch.where(keep, count - 1, total_keep + col - count)
        packed[g].scatter_(0, packed_col, torch.where(keep, pos, torch.full_like(pos, padding)))
        strong = (value >= 0) & (value < CUTOFF_BIT)
        prefix = strong.to(torch.int64).cumsum(0)
        total_strong = int(prefix[-1].item()) if k > 0 else 0
        native_col = torch.where(strong, prefix - 1, total_strong + col - prefix)
        lookup = torch.where(keep, packed_col.to(encoded.dtype), torch.full_like(value, -1))
        if recent_floor is not None:
            stable = limit - 1 - (row - start)
            bank_slot = capacity + block + start + pos - stable
            recent_slot = torch.where(pos >= stable, bank_slot, capacity + (pos % block))
            lookup = torch.where(valid & recent, (-2 - recent_slot).to(encoded.dtype), lookup)
        inverse[g].scatter_(0, native_col, lookup)
    return packed, inverse


def restore_slots_reference(
    slots: torch.Tensor,
    inverse: torch.Tensor,
    owners: torch.Tensor,
    ends: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """Pure-PyTorch reference for ``restore_slots`` (CPU/UT & non-Triton fallback)."""
    num_rows = owners.numel()
    k = slots.size(1)
    batch = ends.numel()
    out = torch.full((num_rows, k), -1, dtype=slots.dtype, device=slots.device)
    for row in range(num_rows):
        req = int(owners[row].item())
        if not (0 <= req < batch):
            continue
        start = int(ends[req - 1].item()) if req > 0 else 0
        end = int(ends[req].item())
        if not (start <= row < end and (end - start) <= width):
            continue
        group = req * width + row - start
        src = inverse[group]
        valid_src = src >= 0
        safe_src = src.clamp(0, k - 1).to(torch.int64)
        gathered = slots[group].gather(0, safe_src)
        direct_slot = (-2 - src).to(slots.dtype)
        out[row] = torch.where(
            src < -1,
            direct_slot,
            torch.where(valid_src, gathered - 1, torch.full_like(gathered, -1)),
        )
    return out


def pack_rows(
    encoded: torch.Tensor,
    ids: torch.Tensor,
    owners: torch.Tensor,
    ends: torch.Tensor,
    visible: torch.Tensor,
    pages: torch.Tensor,
    width: int,
    block: int,
    host_blocks: int,
    padding: int,
    *,
    recent_floor: torch.Tensor | None = None,
    capacity: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, k = encoded.shape
    if k != 2048 or not all(x.is_contiguous() for x in (encoded, ids, owners, ends, visible)):
        raise ValueError("Ordered GLM decode expects contiguous Top-2048 rows and row metadata")
    if not HAS_TRITON or encoded.device.type == "cpu":
        return pack_rows_reference(
            encoded,
            ids,
            owners,
            ends,
            visible,
            pages,
            width,
            block,
            host_blocks,
            padding,
            recent_floor=recent_floor,
            capacity=capacity,
        )
    groups = ids.numel() * width
    packed = encoded.new_empty((groups, k))
    inverse = torch.empty_like(packed)
    _pack[(groups,)](
        ids,
        owners,
        ends,
        visible,
        pages,
        encoded,
        packed,
        inverse,
        ids if recent_floor is None else recent_floor,
        rows,
        width,
        block,
        pages.size(1),
        pages.stride(0),
        pages.stride(1),
        host_blocks,
        padding,
        k,
        recent_floor is not None,
        capacity,
    )
    return packed, inverse


def restore_slots(
    slots: torch.Tensor,
    inverse: torch.Tensor,
    owners: torch.Tensor,
    ends: torch.Tensor,
    width: int,
) -> torch.Tensor:
    if not HAS_TRITON or slots.device.type == "cpu":
        return restore_slots_reference(slots, inverse, owners, ends, width)
    out = slots.new_empty((owners.numel(), slots.size(1)))
    _restore[(out.size(0),)](slots, inverse, owners, ends, out, ends.numel(), width, slots.size(1))
    return out
