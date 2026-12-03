# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.ops.triton.block_table.packed_slots import _store_packed
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Longer scheduled contexts are split across additional request-local workers.
_MAX_CONTEXT_BLOCK_SIZE = 256
_QUERY_BLOCK_SIZE = 16
_SAMPLE_BLOCK_SIZE = 16
# Elements per vector iteration for graph-padding stores, not buffer-size limits.
# Each loop covers the full worker partition regardless of the chosen tile width.
_REQUEST_PADDING_BLOCK_SIZE = 16
_SAMPLE_PADDING_BLOCK_SIZE = 64
_QUERY_PADDING_BLOCK_SIZE = 256


@triton.jit
def _partition_work(num_items, worker_idx, num_workers):
    # Contiguous, disjoint partitions; the first remainder workers get one extra item.
    base = num_items // num_workers
    extra = num_items % num_workers
    begin = worker_idx * base + tl.minimum(worker_idx, extra)
    count = base + tl.where(worker_idx < extra, 1, 0)
    return begin, count


@triton.jit
def _dflash_local_slot(
    positions,
    block_table_ptr,
    block_table_stride,
    req_idx,
    valid,
    block_size,
    block_stride,
    cp_rank,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
):
    # Public tables, DCP ownership and flat slots all use manager blocks.
    if CP_SIZE == 1:
        local_positions = positions
        is_local = True
    else:
        virtual_block_size = block_size * CP_SIZE
        virtual_block_indices = positions // virtual_block_size
        virtual_block_offsets = positions % virtual_block_size
        is_local = virtual_block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
        rounds = virtual_block_offsets // (CP_INTERLEAVE * CP_SIZE)
        remainder = virtual_block_offsets % CP_INTERLEAVE
        local_offsets = rounds * CP_INTERLEAVE + remainder
        local_positions = virtual_block_indices * block_size + local_offsets

    block_indices = tl.minimum(local_positions // block_size, block_table_stride - 1)
    block_numbers = tl.load(
        block_table_ptr + req_idx * block_table_stride + block_indices,
        mask=valid & is_local,
        other=0,
    ).to(tl.int64)
    slot = block_numbers * block_stride + local_positions % block_size
    return tl.where(valid & is_local & (block_numbers != 0), slot, PAD_SLOT_ID)


@triton.jit
def _prepare_dflash_inputs_kernel(
    # Outputs
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_query_slot_mapping_ptr,
    out_context_positions_ptr,
    out_context_slot_mapping_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    out_temperature_ptr,
    out_seeds_ptr,
    # Inputs from target batch
    target_positions_ptr,
    target_query_start_loc_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    # Sampling params
    temperature_ptr,
    seeds_ptr,
    # Block table
    block_table_ptr,
    block_table_stride,
    # Scalars
    parallel_drafting_token_id,
    block_size,
    block_stride,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    QUERY_BLOCK_SIZE: tl.constexpr,
    SAMPLE_BLOCK_SIZE: tl.constexpr,
    REQUEST_PADDING_BLOCK_SIZE: tl.constexpr,
    SAMPLE_PADDING_BLOCK_SIZE: tl.constexpr,
    QUERY_PADDING_BLOCK_SIZE: tl.constexpr,
    packed_coordinates=None,
    packed_flat=None,
    PACKED_PAGE_SHIFT: tl.constexpr = -1,
    PACKED_COMPRESSED: tl.constexpr = 0,
):
    req_idx = tl.program_id(0)
    worker_idx = tl.program_id(1)
    num_reqs = tl.num_programs(0)
    workers_per_req = tl.num_programs(1)

    global_worker_idx = req_idx * workers_per_req + worker_idx
    total_workers = num_reqs * workers_per_req

    # Context
    ctx_start = tl.load(target_query_start_loc_ptr + req_idx)
    ctx_end = tl.load(target_query_start_loc_ptr + req_idx + 1)
    num_ctx = ctx_end - ctx_start
    num_rejected = tl.load(num_rejected_ptr + req_idx)
    valid_ctx_end = ctx_end - num_rejected
    num_valid_ctx = valid_ctx_end - ctx_start

    ctx_begin, ctx_count = _partition_work(num_ctx, worker_idx, workers_per_req)

    ctx_lane = tl.arange(0, BLOCK_SIZE)
    ctx_mask = ctx_lane < ctx_count
    ctx_local = ctx_begin + ctx_lane
    ctx_valid_mask = ctx_mask & (ctx_local < num_valid_ctx)
    ctx_pos_idx = ctx_start + ctx_local

    ctx_pos = tl.load(target_positions_ptr + ctx_pos_idx, mask=ctx_valid_mask, other=0)
    # Text-only: scalar positions are linear KV indices; multimodal/M-RoPE is unsupported.
    ctx_slot = _dflash_local_slot(
        ctx_pos,
        block_table_ptr,
        block_table_stride,
        req_idx,
        ctx_valid_mask,
        block_size,
        block_stride,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
    )

    tl.store(out_context_positions_ptr + ctx_pos_idx, ctx_pos, mask=ctx_mask)
    tl.store(out_context_slot_mapping_ptr + ctx_pos_idx, ctx_slot, mask=ctx_mask)

    # Request state shared by query/sample.
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    has_valid_ctx = num_valid_ctx > 0
    last_pos_idx = tl.where(has_valid_ctx, valid_ctx_end - 1, ctx_start)
    last_pos = tl.load(target_positions_ptr + last_pos_idx, mask=num_ctx > 0, other=0)
    # A fully rejected step restarts at this request's first position.
    last_valid_pos = tl.where(has_valid_ctx, last_pos, last_pos - 1)
    query_base = req_idx * num_query_per_req

    # Query
    query_begin, query_count = _partition_work(num_query_per_req, worker_idx, workers_per_req)

    query_lane = tl.arange(0, QUERY_BLOCK_SIZE)
    query_mask = query_lane < query_count
    query_off = query_begin + query_lane
    query_pos = last_valid_pos + 1 + query_off
    query_idx = query_base + query_off

    # query_off == 0 is always owned by worker 0 under quotient/remainder splitting.
    bonus_token = 0
    if worker_idx == 0:
        num_sampled = tl.load(num_sampled_ptr + req_idx)
        if num_sampled > 0:
            bonus_token = tl.load(last_sampled_ptr + req_state_idx).to(tl.int32)
        else:
            bonus_token = tl.load(next_prefill_tokens_ptr + req_state_idx).to(tl.int32)

    input_id = tl.where(query_off == 0, bonus_token, parallel_drafting_token_id)

    # Keep the full query block for drafting, but only in-range positions own KV slots.
    q_slot = _dflash_local_slot(
        query_pos,
        block_table_ptr,
        block_table_stride,
        req_idx,
        query_mask & (query_pos < max_model_len),
        block_size,
        block_stride,
        cp_rank,
        CP_SIZE,
        CP_INTERLEAVE,
        PAD_SLOT_ID,
    )

    tl.store(out_input_ids_ptr + query_idx, input_id, mask=query_mask)
    tl.store(out_query_positions_ptr + query_idx, tl.minimum(query_pos, max_model_len - 1), mask=query_mask)
    tl.store(out_query_slot_mapping_ptr + query_idx, q_slot, mask=query_mask)
    if PACKED_PAGE_SHIFT >= 0:
        _store_packed(
            packed_coordinates,
            packed_flat,
            query_idx,
            q_slot,
            tl.minimum(query_pos, max_model_len - 1),
            PACKED_PAGE_SHIFT,
            PACKED_COMPRESSED,
            query_mask,
        )

    # Sample
    sample_begin, sample_count = _partition_work(num_speculative_steps, worker_idx, workers_per_req)

    sample_lane = tl.arange(0, SAMPLE_BLOCK_SIZE)
    sample_mask = sample_lane < sample_count
    sample_local = sample_begin + sample_lane
    sample_off = 0 if SAMPLE_FROM_ANCHOR else 1
    sample_query_off = sample_local + sample_off
    sample_mask &= sample_query_off < num_query_per_req

    sample_idx = req_idx * num_speculative_steps + sample_local
    sample_query_idx = query_base + sample_query_off
    sample_query_pos = last_valid_pos + 1 + sample_query_off
    sampled_pos = sample_query_pos + 1 if SAMPLE_FROM_ANCHOR else sample_query_pos

    tl.store(out_sample_indices_ptr + sample_idx, sample_query_idx, mask=sample_mask)
    tl.store(out_sample_pos_ptr + sample_idx, sampled_pos, mask=sample_mask)
    tl.store(out_sample_idx_mapping_ptr + sample_idx, req_state_idx, mask=sample_mask)

    # Per-request scalar state.
    if worker_idx == 0:
        tl.store(out_query_start_loc_ptr + req_idx, query_base)
        tl.store(out_seq_lens_ptr + req_idx, tl.minimum(last_valid_pos + 1 + num_query_per_req, max_model_len))
        tl.store(out_temperature_ptr + req_state_idx, tl.load(temperature_ptr + req_state_idx))
        tl.store(out_seeds_ptr + req_state_idx, tl.load(seeds_ptr + req_state_idx))

    # Graph-safety padding. Each range is balanced across the full launch grid.
    last_query_end = num_reqs * num_query_per_req

    # query_start_loc: [num_reqs, max_num_reqs + 1)
    qs_pad_count = max_num_reqs + 1 - num_reqs
    qs_begin, qs_count = _partition_work(qs_pad_count, global_worker_idx, total_workers)
    qs_begin += num_reqs
    qs_end = qs_begin + qs_count

    for i in range(qs_begin, qs_end, REQUEST_PADDING_BLOCK_SIZE):
        qs_off = i + tl.arange(0, REQUEST_PADDING_BLOCK_SIZE)
        tl.store(out_query_start_loc_ptr + qs_off, last_query_end, mask=qs_off < qs_end)

    # seq_lens: [num_reqs, max_num_reqs)
    seq_pad_count = max_num_reqs - num_reqs
    seq_begin, seq_count = _partition_work(seq_pad_count, global_worker_idx, total_workers)
    seq_begin += num_reqs
    seq_end = seq_begin + seq_count

    for i in range(seq_begin, seq_end, REQUEST_PADDING_BLOCK_SIZE):
        seq_off = i + tl.arange(0, REQUEST_PADDING_BLOCK_SIZE)
        tl.store(out_seq_lens_ptr + seq_off, 0, mask=seq_off < seq_end)

    # Sample buffers: [num_reqs * steps, max_num_reqs * steps)
    sample_pad_start = num_reqs * num_speculative_steps
    sample_pad_count = (max_num_reqs - num_reqs) * num_speculative_steps
    sp_begin, sp_count = _partition_work(sample_pad_count, global_worker_idx, total_workers)
    sp_begin += sample_pad_start
    sp_end = sp_begin + sp_count

    for i in range(sp_begin, sp_end, SAMPLE_PADDING_BLOCK_SIZE):
        sp_off = i + tl.arange(0, SAMPLE_PADDING_BLOCK_SIZE)
        sp_mask = sp_off < sp_end
        tl.store(out_sample_indices_ptr + sp_off, 0, mask=sp_mask)
        tl.store(out_sample_pos_ptr + sp_off, 0, mask=sp_mask)
        tl.store(out_sample_idx_mapping_ptr + sp_off, -1, mask=sp_mask)

    # query_slot_mapping: [num_reqs * query_per_req, max_num_tokens)
    q_pad_start = num_reqs * num_query_per_req
    q_pad_count = max_num_tokens - q_pad_start
    qp_begin, qp_count = _partition_work(q_pad_count, global_worker_idx, total_workers)
    qp_begin += q_pad_start
    qp_end = qp_begin + qp_count

    for i in range(qp_begin, qp_end, QUERY_PADDING_BLOCK_SIZE):
        qp_off = i + tl.arange(0, QUERY_PADDING_BLOCK_SIZE)
        tl.store(out_query_slot_mapping_ptr + qp_off, PAD_SLOT_ID, mask=qp_off < qp_end)
        if PACKED_PAGE_SHIFT >= 0:
            _store_packed(packed_coordinates, packed_flat, qp_off, PAD_SLOT_ID, 0, 0, 0, qp_off < qp_end)


def prepare_dflash_inputs_triton(
    input_buffers: InputBuffers,
    query_slot_mapping: torch.Tensor,
    context_positions: torch.Tensor,
    context_slot_mapping: torch.Tensor,
    sample_indices: torch.Tensor,
    sample_pos: torch.Tensor,
    sample_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    input_batch: InputBatch,
    num_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    last_sampled: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    input_temperature: torch.Tensor,
    input_seeds: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    cp_rank: int,
    cp_size: int,
    cp_interleave: int,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
    sample_from_anchor: bool = False,
    num_reqs_override: int | None = None,
    *,
    block_stride: int | None = None,
) -> None:
    """Prepare DFlash inputs and KV slot mappings for a draft step.

    Args:
        block_size: Manager block size shared by block-table lookup, DCP
            rank ownership and rank-local position calculations.
        block_stride: Physical slot distance between manager blocks,
            defaulting to block_size for contiguous pages.
        num_reqs_override: Caps the number of processed requests. vLLM main
            (#58984) forwards the DP-synced request count during dummy runs so
            the drafter does not process target request padding; the remaining
            slots are graph-safely zeroed below.
    """
    num_reqs = input_batch.num_reqs if num_reqs_override is None else num_reqs_override
    assert 0 < num_reqs <= input_batch.num_reqs

    max_target_query_len = int(input_batch.num_scheduled_tokens[:num_reqs].max())

    init_device_properties_triton()
    vectorcore_count = get_vectorcore_num()

    workers_for_parallelism = max(1, vectorcore_count // num_reqs)
    workers_for_context = max(1, triton.cdiv(max_target_query_len, _MAX_CONTEXT_BLOCK_SIZE))
    workers_for_query = max(1, triton.cdiv(num_query_per_req, _QUERY_BLOCK_SIZE))
    workers_for_sample = max(1, triton.cdiv(num_speculative_steps, _SAMPLE_BLOCK_SIZE))
    workers_per_req = max(
        workers_for_parallelism,
        workers_for_context,
        workers_for_query,
        workers_for_sample,
    )

    max_ctx_per_worker = triton.cdiv(max_target_query_len, workers_per_req)
    block_size_kernel = min(
        _MAX_CONTEXT_BLOCK_SIZE,
        triton.next_power_of_2(max(2, max_ctx_per_worker)),
    )

    if block_size <= 0:
        raise ValueError("Manager block size must be positive.")
    if block_stride is None:
        block_stride = block_size

    target = getattr(input_buffers, "v41_target_packed_slots", None)
    if target is not None:
        target.invalidate()
    plan = getattr(input_buffers, "v41_draft_packed_slots", None)
    packed = plan.by_address.get(query_slot_mapping.data_ptr()) if plan is not None else None
    _prepare_dflash_inputs_kernel[(num_reqs, workers_per_req)](
        input_buffers.input_ids,
        input_buffers.positions,
        input_buffers.query_start_loc,
        input_buffers.seq_lens,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch.positions,
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        last_sampled,
        next_prefill_tokens,
        num_sampled,
        num_rejected,
        input_temperature,
        input_seeds,
        block_table,
        block_table.stride(0),
        parallel_drafting_token_id,
        block_size,
        block_stride,
        num_query_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        SAMPLE_FROM_ANCHOR=sample_from_anchor,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=cp_size,
        CP_INTERLEAVE=cp_interleave,
        BLOCK_SIZE=block_size_kernel,
        QUERY_BLOCK_SIZE=_QUERY_BLOCK_SIZE,
        SAMPLE_BLOCK_SIZE=_SAMPLE_BLOCK_SIZE,
        REQUEST_PADDING_BLOCK_SIZE=_REQUEST_PADDING_BLOCK_SIZE,
        SAMPLE_PADDING_BLOCK_SIZE=_SAMPLE_PADDING_BLOCK_SIZE,
        QUERY_PADDING_BLOCK_SIZE=_QUERY_PADDING_BLOCK_SIZE,
        packed_coordinates=packed.coordinates if packed is not None else None,
        packed_flat=packed.flat if packed is not None else None,
        PACKED_PAGE_SHIFT=packed.page_shift if packed is not None else -1,
        PACKED_COMPRESSED=packed.ratio - 1 if packed is not None else 0,
    )
    if packed is not None:
        packed.batch.publish(input_buffers.query_start_loc, input_buffers.positions, num_reqs, max_num_tokens)
    # Upstream's prepare kernel also writes is_padding: the query rows above are
    # real and the rest up to max_num_tokens is padding. MoE layers in the draft
    # read it to skip padding rows, and graph capture leaves it all True.
    num_query_tokens = num_reqs * num_query_per_req
    input_buffers.is_padding[:num_query_tokens].fill_(False)
    input_buffers.is_padding[num_query_tokens:max_num_tokens].fill_(True)
