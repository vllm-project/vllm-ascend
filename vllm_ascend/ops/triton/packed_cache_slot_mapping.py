# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build packed or native cache slot metadata in one NPU launch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

_SLOT_BLOCK_SIZE = 256
# Initial A2 decode tile; sweep this value on target hardware.
_NATIVE_SLOT_BLOCK_SIZE = 32


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "num_actual_reqs",
        "num_actual_tokens",
        "skip_update",
    ]
)
def _build_packed_cache_slot_mapping_kernel(
    slots_ptr,
    positions_ptr,
    query_start_loc_ptr,
    coordinates_ptr,
    flat_slots_ptr,
    num_tokens,
    num_actual_reqs,
    num_actual_tokens,
    skip_update,
    slot_stride,
    position_stride,
    query_start_stride,
    PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    MASK_ALL_PADDED_ROWS: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = tokens < num_tokens
    slots = tl.load(slots_ptr + tokens * slot_stride, mask=mask, other=-1).to(tl.int64)
    valid = mask & (slots >= 0)
    # Packed planes explicitly mask all padded rows. Native SWA/C1 consume
    # producer PAD slots, while native C2 also checks the live request bound.
    if MASK_ALL_PADDED_ROWS or COMPRESS_RATIO == 2:
        request_end = tl.load(query_start_loc_ptr + num_actual_reqs * query_start_stride).to(tl.int64)
        valid &= tokens < tl.minimum(request_end, num_actual_tokens)

    if COMPRESS_RATIO == 2:
        if MASK_ALL_PADDED_ROWS:
            valid &= ((slots + 1) % 2) == 0
        else:
            valid &= (slots & 1) == 1
        positions = tl.load(
            positions_ptr + tokens * position_stride,
            mask=mask,
            other=0,
        ).to(tl.int64)
        if MASK_ALL_PADDED_ROWS:
            valid &= ((positions % 2) == 1) & (skip_update == 0)
            physical = slots // 2
        else:
            valid &= ((positions & 1) == 1) & (skip_update == 0)
            physical = slots >> 1
    else:
        physical = slots

    safe_physical = tl.maximum(physical, 0)
    flat_slots = tl.where(valid, physical, -1)
    if PAGE_SHIFT >= 0:
        pages = tl.where(valid, safe_physical >> PAGE_SHIFT, -1)
        rows = tl.where(valid, safe_physical & (PAGE_SIZE - 1), -1)
    else:
        pages = tl.where(valid, safe_physical // PAGE_SIZE, -1)
        rows = tl.where(valid, safe_physical % PAGE_SIZE, -1)
    tl.store(flat_slots_ptr + tokens, flat_slots, mask=mask)
    tl.store(coordinates_ptr + tokens * 2, pages, mask=mask)
    tl.store(coordinates_ptr + tokens * 2 + 1, rows, mask=mask)


def _slot_launch_config(page_size: int, mask_all_padded_rows: bool) -> tuple[int, int]:
    # Keep the existing A5 arithmetic and tile unchanged.
    if mask_all_padded_rows:
        return _SLOT_BLOCK_SIZE, -1
    page_shift = page_size.bit_length() - 1 if page_size > 0 and (page_size & (page_size - 1)) == 0 else -1
    return _NATIVE_SLOT_BLOCK_SIZE, page_shift


def build_packed_cache_slot_mapping(
    slots: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_tokens: int,
    num_actual_reqs: int,
    num_actual_tokens: int,
    page_size: int,
    compress_ratio: int,
    *,
    skip_update: bool = False,
    mask_all_padded_rows: bool = True,
    coordinates_output: torch.Tensor,
    flat_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish coordinate and flat packed cache addresses together.

    Packed planes mask the live token range for all ratios. Native SWA/C1
    trust producer PAD slots; native C2 also applies the live token bound.
    """
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if not mask_all_padded_rows and page_size <= 0:
        raise ValueError("page_size must be positive")
    if num_tokens:
        block_size, page_shift = _slot_launch_config(page_size, mask_all_padded_rows)
        _build_packed_cache_slot_mapping_kernel[(triton.cdiv(num_tokens, block_size),)](
            slots,
            positions,
            query_start_loc,
            coordinates_output,
            flat_output,
            num_tokens,
            num_actual_reqs,
            num_actual_tokens,
            int(skip_update),
            slots.stride(0),
            positions.stride(0),
            query_start_loc.stride(0),
            PAGE_SIZE=page_size,
            COMPRESS_RATIO=compress_ratio,
            MASK_ALL_PADDED_ROWS=mask_all_padded_rows,
            PAGE_SHIFT=page_shift,
            BLOCK_SIZE=block_size,
        )
    return coordinates_output, flat_output


@triton.jit(do_not_specialize=["num_tokens", "num_actual_reqs", "num_actual_tokens", "skip_update"])
def _build_packed_cache_slot_mapping_batch_kernel(
    pointers_ptr,
    positions_ptr,
    query_start_loc_ptr,
    num_tokens,
    num_actual_reqs,
    num_actual_tokens,
    skip_update,
    slot_stride,
    position_stride,
    query_start_stride,
    PAGE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    SLOTS_ARE_INT32: tl.constexpr,
    MASK_ALL_PADDED_ROWS: tl.constexpr,
    PAGE_SHIFT: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Each group owns its slot inputs and persistent output buffers. Request
    # coordinates and compression policy are shared across this launch.
    group = pointers_ptr + tl.program_id(1) * 3
    if SLOTS_ARE_INT32:
        slots = tl.load(group).to(tl.pointer_type(tl.int32))
    else:
        slots = tl.load(group).to(tl.pointer_type(tl.int64))
    coordinates = tl.load(group + 1).to(tl.pointer_type(tl.int32))
    flat_slots = tl.load(group + 2).to(tl.pointer_type(tl.int64))
    _build_packed_cache_slot_mapping_kernel(
        slots,
        positions_ptr,
        query_start_loc_ptr,
        coordinates,
        flat_slots,
        num_tokens,
        num_actual_reqs,
        num_actual_tokens,
        skip_update,
        slot_stride,
        position_stride,
        query_start_stride,
        PAGE_SIZE,
        COMPRESS_RATIO,
        MASK_ALL_PADDED_ROWS,
        PAGE_SHIFT,
        BLOCK_SIZE,
    )


@dataclass(slots=True)
class PackedCacheSlotMapping:
    slots: torch.Tensor
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    num_tokens: int
    num_actual_reqs: int
    num_actual_tokens: int
    page_size: int
    compress_ratio: int
    skip_update: bool
    coordinates: torch.Tensor
    flat_slots: torch.Tensor
    mask_all_padded_rows: bool = True

    def run(self) -> None:
        build_packed_cache_slot_mapping(
            self.slots,
            self.positions,
            self.query_start_loc,
            self.num_tokens,
            self.num_actual_reqs,
            self.num_actual_tokens,
            self.page_size,
            self.compress_ratio,
            skip_update=self.skip_update,
            mask_all_padded_rows=self.mask_all_padded_rows,
            coordinates_output=self.coordinates,
            flat_output=self.flat_slots,
        )

    def batch_key(self) -> tuple | None:
        if not (
            self.num_tokens
            and (self.mask_all_padded_rows or self.page_size > 0)
            and self.compress_ratio in (1, 2)
            and self.slots.dtype in (torch.int32, torch.int64)
            and self.positions.dtype == self.flat_slots.dtype == torch.int64
            and self.query_start_loc.dtype == self.coordinates.dtype == torch.int32
            and self.coordinates.is_contiguous()
            and self.flat_slots.is_contiguous()
        ):
            return None
        return (
            self.slots.device,
            self.positions.data_ptr(),
            self.query_start_loc.data_ptr(),
            self.num_tokens,
            self.num_actual_reqs,
            self.num_actual_tokens,
            self.page_size,
            self.compress_ratio,
            self.skip_update,
            self.slots.stride(0),
            self.positions.stride(0),
            self.query_start_loc.stride(0),
            self.slots.dtype,
            self.mask_all_padded_rows,
        )


PackedSlotGroup = tuple["AscendDSAV41MetadataBuilder", PackedCacheSlotMapping]


def _outputs_may_overlap(entries: list[PackedSlotGroup]) -> bool:
    intervals: dict[torch.device, list[tuple[int, int]]] = {}
    for _, job in entries:
        for tensor in (job.coordinates, job.flat_slots):
            if not tensor.numel():
                continue
            if not tensor.is_contiguous():
                return True
            start = tensor.data_ptr()
            end = start + tensor.numel() * tensor.element_size()
            intervals.setdefault(tensor.device, []).append((start, end))

    for ranges in intervals.values():
        ranges.sort()
        for previous, current in zip(ranges, ranges[1:]):
            if current[0] < previous[1]:
                return True
    return False


def flush_packed_cache_slot_mappings(entries: list[PackedSlotGroup]) -> None:
    """Publish deferred cache addresses before the first dependent metadata kernel."""
    # Grouping can reorder writes even across different dispatch buckets.
    if len(entries) < 2 or torch.npu.is_current_stream_capturing() or _outputs_may_overlap(entries):
        for _, job in entries:
            job.run()
        entries.clear()
        return

    batches: dict[tuple, list[PackedSlotGroup]] = {}
    for owner, job in entries:
        key = job.batch_key()
        if key is None:
            job.run()
        else:
            batches.setdefault(key, []).append((owner, job))

    for batch in batches.values():
        owner, first = batch[0]
        if len(batch) == 1:
            first.run()
            continue
        buffers = [(job.slots, job.coordinates, job.flat_slots) for _, job in batch]
        addresses = tuple(tuple(tensor.data_ptr() for tensor in group) for group in buffers)
        record = getattr(owner, "_packed_slot_pointer_record", None)
        if record is None or record[0] != addresses:
            pointers = torch.tensor(addresses, dtype=torch.int64, device=first.slots.device)
            # Keep the addresses and pointed-to buffers alive across replays.
            owner._packed_slot_pointer_record = (addresses, pointers, buffers)
        else:
            pointers = record[1]
        block_size, page_shift = _slot_launch_config(first.page_size, first.mask_all_padded_rows)
        _build_packed_cache_slot_mapping_batch_kernel[(triton.cdiv(first.num_tokens, block_size), len(batch))](
            pointers,
            first.positions,
            first.query_start_loc,
            first.num_tokens,
            first.num_actual_reqs,
            first.num_actual_tokens,
            int(first.skip_update),
            first.slots.stride(0),
            first.positions.stride(0),
            first.query_start_loc.stride(0),
            PAGE_SIZE=first.page_size,
            COMPRESS_RATIO=first.compress_ratio,
            SLOTS_ARE_INT32=first.slots.dtype == torch.int32,
            MASK_ALL_PADDED_ROWS=first.mask_all_padded_rows,
            PAGE_SHIFT=page_shift,
            BLOCK_SIZE=block_size,
        )
    entries.clear()
