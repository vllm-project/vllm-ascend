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

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)

# Longer scheduled contexts are split across additional request-local workers.
_MAX_CONTEXT_BLOCK_SIZE = 256
# Every reachable value of the dynamic tile width (see _context_tile_width).
_CONTEXT_TILE_WIDTHS = (2, 4, 8, 16, 32, 64, 128, 256)
_QUERY_BLOCK_SIZE = 16
_SAMPLE_BLOCK_SIZE = 16
# Elements per vector iteration for graph-padding stores, not buffer-size limits.
# Each loop covers the full worker partition regardless of the chosen tile width.
_REQUEST_PADDING_BLOCK_SIZE = 16
_SAMPLE_PADDING_BLOCK_SIZE = 64
_QUERY_PADDING_BLOCK_SIZE = 256


def _workers_per_req(
    num_reqs: int,
    vectorcore_count: int,
    max_target_query_len: int,
    num_query_per_req: int,
    num_speculative_steps: int,
) -> int:
    """Derive the request-local worker count for the 2-D launch grid."""
    workers_for_parallelism = max(1, vectorcore_count // num_reqs)
    workers_for_context = max(1, triton.cdiv(max_target_query_len, _MAX_CONTEXT_BLOCK_SIZE))
    workers_for_query = max(1, triton.cdiv(num_query_per_req, _QUERY_BLOCK_SIZE))
    workers_for_sample = max(1, triton.cdiv(num_speculative_steps, _SAMPLE_BLOCK_SIZE))
    return max(
        workers_for_parallelism,
        workers_for_context,
        workers_for_query,
        workers_for_sample,
    )


def _context_tile_width(max_target_query_len: int, workers_per_req: int) -> int:
    """Derive the kernel context tile width (the BLOCK_SIZE constexpr).

    The reachable value set is exactly ``_CONTEXT_TILE_WIDTHS``; the warmup
    wrapper precompiles all buckets so no width is compiled for the first
    time during serving (see #20334).
    """
    max_ctx_per_worker = triton.cdiv(max_target_query_len, workers_per_req)
    return min(
        _MAX_CONTEXT_BLOCK_SIZE,
        triton.next_power_of_2(max(2, max_ctx_per_worker)),
    )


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


@triton.jit(do_not_specialize=["block_table_stride"])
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

    workers_per_req = _workers_per_req(
        num_reqs,
        vectorcore_count,
        max_target_query_len,
        num_query_per_req,
        num_speculative_steps,
    )
    block_size_kernel = _context_tile_width(max_target_query_len, workers_per_req)

    if block_size <= 0:
        raise ValueError("Manager block size must be positive.")
    if block_stride is None:
        block_stride = block_size

    _PREPARE_DFLASH_INPUTS_KERNEL(
        input_buffers,
        query_slot_mapping,
        context_positions,
        context_slot_mapping,
        sample_indices,
        sample_pos,
        sample_idx_mapping,
        temperature,
        seeds,
        input_batch,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        input_temperature,
        input_seeds,
        block_table,
        block_size=block_size,
        cp_rank=cp_rank,
        cp_size=cp_size,
        cp_interleave=cp_interleave,
        parallel_drafting_token_id=parallel_drafting_token_id,
        num_query_per_req=num_query_per_req,
        num_speculative_steps=num_speculative_steps,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=max_model_len,
        sample_from_anchor=sample_from_anchor,
        num_reqs=num_reqs,
        workers_per_req=workers_per_req,
        block_size_kernel=block_size_kernel,
        block_stride=block_stride,
    )
    # Upstream's prepare kernel also writes is_padding: the query rows above are
    # real and the rest up to max_num_tokens is padding. MoE layers in the draft
    # read it to skip padding rows, and graph capture leaves it all True.
    num_query_tokens = num_reqs * num_query_per_req
    input_buffers.is_padding[:num_query_tokens].fill_(False)
    input_buffers.is_padding[num_query_tokens:max_num_tokens].fill_(True)


class PrepareDFlashInputsKernel(AscendTritonJitKernel["PrepareDFlashInputsKernel.CompileKey"]):
    """Warmup-enabled owner of ``_prepare_dflash_inputs_kernel``.

    The Triton specialization key is the product of the constexpr values
    tracked in ``CompileKey`` and the default scalar-specialization classes
    of the non-``do_not_specialize`` scalars. Within one serving process
    all of the latter are fixed by the configuration except
    ``block_size_kernel``, whose reachable set is exactly
    ``_CONTEXT_TILE_WIDTHS`` — so ``get_warmup_keys`` below enumerates a
    closed key space and no width is ever hit cold during serving (see
    #20334). ``block_table_stride`` is ``do_not_specialize``d on the
    kernel: it varies with request lengths and would otherwise re-open the
    key space via divisibility specialization.
    """

    kernel = _prepare_dflash_inputs_kernel

    @dataclass(frozen=True)
    class CompileKey:
        # constexpr values (vary by serving configuration)
        block_size_kernel: int  # BLOCK_SIZE: the dynamic specialization dimension
        sample_from_anchor: bool  # SAMPLE_FROM_ANCHOR
        cp_size: int  # CP_SIZE
        cp_interleave: int  # CP_INTERLEAVE
        # default scalar-specialization classes of the remaining kernel scalars.
        # Triton hashes the specialization class, not the raw value, so these
        # fields store triton_scalar_specialization_rep values and the key
        # matches the runtime specialization exactly.
        block_size: int
        block_stride: int
        parallel_drafting_token_id: int
        num_query_per_req: int
        num_speculative_steps: int
        max_num_reqs: int
        max_num_tokens: int
        max_model_len: int
        cp_rank: int

    def dispatch(
        self,
        *,
        block_size: int,
        block_stride: int,
        cp_rank: int,
        cp_size: int,
        cp_interleave: int,
        parallel_drafting_token_id: int,
        num_query_per_req: int,
        num_speculative_steps: int,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        sample_from_anchor: bool,
        block_size_kernel: int,
    ) -> "PrepareDFlashInputsKernel.CompileKey":
        return self.CompileKey(
            block_size_kernel=block_size_kernel,
            sample_from_anchor=sample_from_anchor,
            cp_size=cp_size,
            cp_interleave=cp_interleave,
            block_size=triton_scalar_specialization_rep(block_size),
            block_stride=triton_scalar_specialization_rep(block_stride),
            parallel_drafting_token_id=triton_scalar_specialization_rep(parallel_drafting_token_id),
            num_query_per_req=triton_scalar_specialization_rep(num_query_per_req),
            num_speculative_steps=triton_scalar_specialization_rep(num_speculative_steps),
            max_num_reqs=triton_scalar_specialization_rep(max_num_reqs),
            max_num_tokens=triton_scalar_specialization_rep(max_num_tokens),
            max_model_len=triton_scalar_specialization_rep(max_model_len),
            cp_rank=triton_scalar_specialization_rep(cp_rank),
        )

    def get_warmup_keys(
        self,
        *,
        block_size: int,
        block_stride: int,
        cp_size: int,
        cp_interleave: int,
        parallel_drafting_token_id: int,
        num_query_per_req: int,
        num_speculative_steps: int,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        cp_ranks: range,
    ) -> list["PrepareDFlashInputsKernel.CompileKey"]:
        """One key per (tile width, sample_from_anchor, cp rank); identical reps
        across ranks deduplicate in the registry. Both ``sample_from_anchor``
        variants are enumerated because the live drafter may use either
        (see the pinned DFlashSpeculator caller in upstream vLLM).
        PAD_SLOT_ID and the QUERY/SAMPLE/PADDING block sizes are module-level
        constants and never change, so they are not part of the key."""
        keys: list[PrepareDFlashInputsKernel.CompileKey] = []
        for sample_from_anchor in (False, True):
            for cp_rank in cp_ranks:
                for block_size_kernel in _CONTEXT_TILE_WIDTHS:
                    keys.append(
                        self.dispatch(
                            block_size=block_size,
                            block_stride=block_stride,
                            cp_rank=cp_rank,
                            cp_size=cp_size,
                            cp_interleave=cp_interleave,
                            parallel_drafting_token_id=parallel_drafting_token_id,
                            num_query_per_req=num_query_per_req,
                            num_speculative_steps=num_speculative_steps,
                            max_num_reqs=max_num_reqs,
                            max_num_tokens=max_num_tokens,
                            max_model_len=max_model_len,
                            sample_from_anchor=sample_from_anchor,
                            block_size_kernel=block_size_kernel,
                        )
                    )
        return keys

    def warmup_inputs(self, compile_key: "PrepareDFlashInputsKernel.CompileKey") -> dict[str, Any]:
        """Compile-only metadata mirroring runtime argument shapes; the
        kernel is compiled, never launched. Scalars carry specialization-rep
        values so the compiled variant matches the runtime specialization
        class; grid values are arbitrary (grid dims do not join the key)."""
        key = compile_key
        input_buffers = SimpleNamespace(
            input_ids=TritonWarmupTensor(torch.int32, shape=(1,)),
            positions=TritonWarmupTensor(torch.int64, shape=(1,)),
            query_start_loc=TritonWarmupTensor(torch.int32, shape=(2,)),
            seq_lens=TritonWarmupTensor(torch.int32, shape=(1,)),
        )
        input_batch = SimpleNamespace(
            positions=TritonWarmupTensor(torch.int64, shape=(1,)),
            query_start_loc=TritonWarmupTensor(torch.int32, shape=(2,)),
            # idx_mapping is int64 at runtime (DFlashSpeculator via np.intp);
            # Triton includes pointer dtypes in the compile signature.
            idx_mapping=TritonWarmupTensor(torch.int64, shape=(1,)),
        )
        return dict(
            input_buffers=input_buffers,
            query_slot_mapping=TritonWarmupTensor(torch.int32, shape=(1,)),
            context_positions=TritonWarmupTensor(torch.int64, shape=(1,)),
            context_slot_mapping=TritonWarmupTensor(torch.int32, shape=(1,)),
            sample_indices=TritonWarmupTensor(torch.int64, shape=(1,)),
            sample_pos=TritonWarmupTensor(torch.int64, shape=(1,)),
            # sample_idx_mapping is int64 at runtime (allocated as int64 by
            # the speculator; Triton includes pointer dtypes in the compile
            # signature, so warming with int32 would miss the cache).
            sample_idx_mapping=TritonWarmupTensor(torch.int64, shape=(1,)),
            temperature=TritonWarmupTensor(torch.float32, shape=(1,)),
            seeds=TritonWarmupTensor(torch.int64, shape=(1,)),
            input_batch=input_batch,
            num_sampled=TritonWarmupTensor(torch.int32, shape=(1,)),
            num_rejected=TritonWarmupTensor(torch.int32, shape=(1,)),
            last_sampled=TritonWarmupTensor(torch.int64, shape=(1,)),
            next_prefill_tokens=TritonWarmupTensor(torch.int32, shape=(1,)),
            input_temperature=TritonWarmupTensor(torch.float32, shape=(1,)),
            input_seeds=TritonWarmupTensor(torch.int64, shape=(1,)),
            block_table=TritonWarmupTensor(torch.int32, shape=(1, 1), strides=(1, 1)),
            block_size=key.block_size,
            block_stride=key.block_stride,
            cp_rank=key.cp_rank,
            cp_size=key.cp_size,
            cp_interleave=key.cp_interleave,
            parallel_drafting_token_id=key.parallel_drafting_token_id,
            num_query_per_req=key.num_query_per_req,
            num_speculative_steps=key.num_speculative_steps,
            max_num_reqs=key.max_num_reqs,
            max_num_tokens=key.max_num_tokens,
            max_model_len=key.max_model_len,
            sample_from_anchor=key.sample_from_anchor,
            num_reqs=1,
            workers_per_req=1,
            block_size_kernel=key.block_size_kernel,
        )

    @kernel_launcher
    def __call__(
        self,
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
        *,
        block_size: int,
        block_stride: int,
        cp_rank: int,
        cp_size: int,
        cp_interleave: int,
        parallel_drafting_token_id: int,
        num_query_per_req: int,
        num_speculative_steps: int,
        max_num_reqs: int,
        max_num_tokens: int,
        max_model_len: int,
        sample_from_anchor: bool,
        num_reqs: int,
        workers_per_req: int,
        block_size_kernel: int,
    ) -> LaunchSpec:
        return (num_reqs, workers_per_req), dict(
            out_input_ids_ptr=input_buffers.input_ids,
            out_query_positions_ptr=input_buffers.positions,
            out_query_start_loc_ptr=input_buffers.query_start_loc,
            out_seq_lens_ptr=input_buffers.seq_lens,
            out_query_slot_mapping_ptr=query_slot_mapping,
            out_context_positions_ptr=context_positions,
            out_context_slot_mapping_ptr=context_slot_mapping,
            out_sample_indices_ptr=sample_indices,
            out_sample_pos_ptr=sample_pos,
            out_sample_idx_mapping_ptr=sample_idx_mapping,
            out_temperature_ptr=temperature,
            out_seeds_ptr=seeds,
            target_positions_ptr=input_batch.positions,
            target_query_start_loc_ptr=input_batch.query_start_loc,
            idx_mapping_ptr=input_batch.idx_mapping,
            last_sampled_ptr=last_sampled,
            next_prefill_tokens_ptr=next_prefill_tokens,
            num_sampled_ptr=num_sampled,
            num_rejected_ptr=num_rejected,
            temperature_ptr=input_temperature,
            seeds_ptr=input_seeds,
            block_table_ptr=block_table,
            block_table_stride=block_table.stride(0),
            parallel_drafting_token_id=parallel_drafting_token_id,
            block_size=block_size,
            block_stride=block_stride,
            num_query_per_req=num_query_per_req,
            num_speculative_steps=num_speculative_steps,
            max_num_reqs=max_num_reqs,
            max_num_tokens=max_num_tokens,
            max_model_len=max_model_len,
            cp_rank=cp_rank,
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
        )


_PREPARE_DFLASH_INPUTS_KERNEL = PrepareDFlashInputsKernel()


def register_dflash_prepare_inputs_warmup(
    *,
    block_size: int,
    block_stride: int,
    cp_size: int,
    cp_interleave: int,
    parallel_drafting_token_id: int,
    num_query_per_req: int,
    num_speculative_steps: int,
    max_num_reqs: int,
    max_num_tokens: int,
    max_model_len: int,
) -> bool:
    """Register the DFlash input kernel for warmup compilation.

    ``block_size_kernel`` (the tile width) is the only key dimension that
    varies after startup; ``get_warmup_keys`` expands it over all
    ``_CONTEXT_TILE_WIDTHS`` buckets and both ``sample_from_anchor``
    variants, so no key is compiled for the first time during serving.
    The block-table stride is ``do_not_specialize``d on the kernel and
    therefore not part of the key. No-op outside an active registry window.
    """
    return _PREPARE_DFLASH_INPUTS_KERNEL.register_warmup(
        block_size=block_size,
        block_stride=block_stride,
        cp_size=cp_size,
        cp_interleave=cp_interleave,
        parallel_drafting_token_id=parallel_drafting_token_id,
        num_query_per_req=num_query_per_req,
        num_speculative_steps=num_speculative_steps,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=max_model_len,
        cp_ranks=range(cp_size),
    )
