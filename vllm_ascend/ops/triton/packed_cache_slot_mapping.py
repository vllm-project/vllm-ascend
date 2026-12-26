# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build packed cache slot metadata in one NPU launch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm_ascend.attention.dsa_v41 import AscendDSAV41MetadataBuilder

_SLOT_BLOCK_SIZE = 256
# With five physical SWA groups on Atlas A2, an 8-token tile had the lowest
# mean kernel time across 42 replay lengths (128 to 4096 tokens), both with
# warm buffers and after L2 eviction. Use the same tile for warmup and serving.
_GROUPED_SLOT_BLOCK_SIZE = 8


@triton.jit
def _store_slot_coordinates(coordinates_ptr, tokens, mask, physical, valid, page_size):
    safe = tl.maximum(physical, 0)
    pages = safe // page_size
    rows = safe - pages * page_size
    tl.store(coordinates_ptr + tokens * 2, tl.where(valid, pages, -1), mask=mask)
    tl.store(coordinates_ptr + tokens * 2 + 1, tl.where(valid, rows, -1), mask=mask)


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
    BLOCK_SIZE: tl.constexpr,
):
    tokens = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = tokens < num_tokens
    slots = tl.load(slots_ptr + tokens * slot_stride, mask=mask, other=-1).to(tl.int64)
    request_end = tl.load(query_start_loc_ptr + num_actual_reqs * query_start_stride).to(tl.int64)
    valid_end = tl.minimum(request_end, num_actual_tokens)
    # Full graphs keep a fixed token carrier whose padded tail may still hold
    # slot IDs from an earlier replay.  Never let those rows write any packed cache
    # plane, including the uncompressed SWA/C1 planes.
    valid = mask & (tokens < valid_end) & (slots >= 0)

    if COMPRESS_RATIO == 2:
        valid &= ((slots + 1) % 2) == 0
        positions = tl.load(
            positions_ptr + tokens * position_stride,
            mask=mask,
            other=0,
        ).to(tl.int64)
        valid &= ((positions % 2) == 1) & (skip_update == 0)
        physical = slots // 2
    else:
        physical = slots

    tl.store(flat_slots_ptr + tokens, tl.where(valid, physical, -1), mask=mask)
    _store_slot_coordinates(coordinates_ptr, tokens, mask, physical, valid, PAGE_SIZE)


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
    coordinates_output: torch.Tensor,
    flat_output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish coordinate and flat packed cache addresses together.

    This replaces the eager GE/Add/Remainder/And/Div/Where/Copy chain used by
    every KV cache group. Ratio-2 completion and padded-row masking follow the
    existing metadata builder contract exactly.
    """
    if compress_ratio not in (1, 2):
        raise ValueError("compress_ratio must be 1 or 2")
    if num_tokens:
        block_size = _SLOT_BLOCK_SIZE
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
        BLOCK_SIZE,
    )


@triton.jit(do_not_specialize=["num_tokens", "group_stride", "token_stride"])
def _build_grouped_slot_coordinates_kernel(
    slots_ptr,
    specs_ptr,
    coords_ptr,
    num_tokens,
    group_stride,
    token_stride,
    BLOCK_SIZE: tl.constexpr,
):
    group = tl.program_id(1)
    source = tl.load(specs_ptr + 2 * group)
    page_size = tl.load(specs_ptr + 2 * group + 1).to(tl.int64)
    tokens = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = tokens < num_tokens
    slots = tl.load(slots_ptr + source * group_stride + tokens * token_stride, mask=mask, other=-1)
    coords = coords_ptr + group * num_tokens * 2
    _store_slot_coordinates(coords, tokens, mask, slots.to(tl.int64), slots >= 0, page_size)


def build_grouped_slot_coordinates(
    global_slots: torch.Tensor, group_specs: torch.Tensor, coords: torch.Tensor, *, warmup: bool = False
) -> None:
    """Write contiguous [groups, tokens, 2] coordinates for (slot row, page size) pairs."""
    num_groups, num_tokens = group_specs.shape[0], global_slots.shape[1]
    if num_groups and num_tokens:
        _build_grouped_slot_coordinates_kernel.run(
            global_slots,
            group_specs,
            coords,
            num_tokens,
            global_slots.stride(0),
            global_slots.stride(1),
            BLOCK_SIZE=_GROUPED_SLOT_BLOCK_SIZE,
            grid=(triton.cdiv(num_tokens, _GROUPED_SLOT_BLOCK_SIZE), num_groups),
            warmup=warmup,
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
            coordinates_output=self.coordinates,
            flat_output=self.flat_slots,
        )

    def batch_key(self) -> tuple | None:
        if not (
            self.num_tokens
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
        _build_packed_cache_slot_mapping_batch_kernel[(triton.cdiv(first.num_tokens, _SLOT_BLOCK_SIZE), len(batch))](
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
            BLOCK_SIZE=_SLOT_BLOCK_SIZE,
        )
    entries.clear()
