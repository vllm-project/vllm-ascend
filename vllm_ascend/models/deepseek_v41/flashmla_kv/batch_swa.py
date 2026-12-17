# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Batch canonical decode SWA windows across independent cache groups."""

from typing import Any

import torch
from vllm.triton_utils import tl, triton

from .decode_metadata import MAX_MAPPING_PROGRAMS, build_swa_rows

SWAGroup = tuple[Any, Any, tuple[torch.Tensor, ...], torch.Tensor]


@triton.jit(do_not_specialize=["tokens", "requests"])
def _batch_swa(
    query_start_loc,
    positions,
    pointers,
    tokens,
    requests,
    TableStride: tl.constexpr,
    PageCount: tl.constexpr,
    Width: tl.constexpr,
    PageSize: tl.constexpr,
    TopK: tl.constexpr,
    ReqBlock: tl.constexpr,
    TileRows: tl.constexpr,
    Slot64: tl.constexpr,
):
    group = tl.program_id(1)
    record = pointers + group * 7
    if Slot64:
        slots = tl.load(record).to(tl.pointer_type(tl.int64))
    else:
        slots = tl.load(record).to(tl.pointer_type(tl.int32))
    pages = tl.load(record + 1).to(tl.pointer_type(tl.int32))
    physical = tl.load(record + 2).to(tl.pointer_type(tl.int32))
    safe = tl.load(record + 3).to(tl.pointer_type(tl.int32))
    invalid = tl.load(record + 4).to(tl.pointer_type(tl.int8))
    long_lens = tl.load(record + 5).to(tl.pointer_type(tl.int32))
    write = tl.load(record + 6).to(tl.pointer_type(tl.int32))
    req_ids = tl.arange(0, ReqBlock)
    limits = tl.load(query_start_loc + 1 + req_ids, req_ids < requests, 0).to(tl.int32)
    last = tl.load(query_start_loc + requests).to(tl.int32)
    cols = tl.arange(0, Width)
    for tile in range(tl.program_id(0), tl.cdiv(tokens, TileRows), tl.num_programs(0)):
        row = tile * TileRows + tl.arange(0, TileRows)
        inrange = row < tokens
        owner = tl.minimum(
            tl.sum(((req_ids[None, :] < requests) & (row[:, None] >= limits[None, :])).to(tl.int32), 1), requests - 1
        )
        slot = tl.load(slots + row, inrange, -1)
        live = inrange & (row < last) & (slot >= 0)
        pos = tl.load(positions + row, live, 0).to(tl.int32)
        start = tl.maximum(pos + 1 - Width, 0)
        first = start // PageSize
        left = tl.load(pages + owner * TableStride + first, live & (first < PageCount), 0).to(tl.int32)
        right = tl.load(
            pages + owner * TableStride + first + 1, live & (first + 1 < PageCount) & (pos // PageSize == first + 1), 0
        ).to(tl.int32)
        logical = start[:, None] + cols[None, :]
        page = tl.where(logical // PageSize == first[:, None], left[:, None], right[:, None])
        good = live[:, None] & (logical <= pos[:, None]) & (page > 0)
        tl.store(
            physical + row[:, None] * Width + cols[None, :],
            tl.where(good, page * PageSize + logical % PageSize, -1),
            inrange[:, None],
        )
        tl.store(safe + row, pos, inrange)
        tl.store(invalid + row, live == 0, inrange)
        tl.store(long_lens + row, tl.where(live, TopK, 0), inrange)
        tl.store(write + row, slot.to(tl.int32), inrange)


def can_batch(req, builder):
    tokens = req.num_input_tokens
    window = builder.common_v41_batch_metadata.get(f"a5-causal-swa:w{builder._window_size}")
    return (
        req.causal
        and req.num_prefills == 0
        and req.replay_seq_lens is None
        and window is not None
        and req.ori_sparse_indices is window[0]
        and req.ori_topk_length is window[1]
        and req.storage_block_size == builder._window_size == 128
        and window[0].shape[-1] == 128
        and min(req.positions.numel(), req.flat_slot_mapping.numel(), window[0].shape[0], window[1].numel()) >= tokens
        and req.positions.ndim == req.flat_slot_mapping.ndim == 1
        and req.positions.is_contiguous()
        and req.flat_slot_mapping.is_contiguous()
        and req.flat_slot_mapping.dtype in (torch.int32, torch.int64)
        and req.block_table.dtype == torch.int32
        and req.block_table.stride(1) == 1
        and req.query_start_loc.is_contiguous()
        and req.query_start_loc.numel() == req.num_reqs + 1
        and req.block_table.shape[0] >= req.num_reqs
    )


def flush_swa_groups(entries: list[SWAGroup]) -> None:
    batches: dict[tuple[object, ...], list[SWAGroup]] = {}
    for builder, req, rows, write in entries:
        key = (
            req.positions.device,
            req.positions.data_ptr(),
            req.query_start_loc.data_ptr(),
            req.num_input_tokens,
            req.num_reqs,
            req.block_table.shape[1],
            req.block_table.stride(0),
            req.flat_slot_mapping.dtype,
            req.flashmla_long_topk,
        )
        batches.setdefault(key, []).append((builder, req, rows, write))

    for batch in batches.values():
        # Capture keeps explicit tensor arguments. Batch the metadata refresh ahead of replay.
        if len(batch) < 2 or torch.npu.is_current_stream_capturing():
            for _, req, rows, write in batch:
                build_swa_rows(
                    req,
                    req.ori_sparse_indices,
                    req.ori_topk_length,
                    req.positions,
                    req.flashmla_long_topk,
                    rows,
                    write_slots=write,
                )
            continue
        first_builder, first, _, _ = batch[0]
        fields = [(req.flat_slot_mapping, req.block_table, *rows, write) for _, req, rows, write in batch]
        addresses = tuple(tuple(t.data_ptr() for t in group) for group in fields)
        cached = getattr(first_builder, "_flashmla_swa_pointer_record", None)
        if cached is None or cached[0] != addresses:
            descriptor = torch.tensor(addresses, dtype=torch.int64, device=first.positions.device)
            # Retain the pointed-to storages and the device record while this layout is in use.
            first_builder._flashmla_swa_pointer_record = (addresses, descriptor, fields)
        else:
            descriptor = cached[1]
        tokens = first.num_input_tokens
        _batch_swa[(min(MAX_MAPPING_PROGRAMS, triton.cdiv(tokens, 16)), len(batch))](
            first.query_start_loc,
            first.positions,
            descriptor,
            tokens,
            first.num_reqs,
            first.block_table.stride(0),
            first.block_table.shape[1],
            128,
            128,
            first.flashmla_long_topk,
            triton.next_power_of_2(first.num_reqs),
            16,
            first.flat_slot_mapping.dtype == torch.int64,
        )
