# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton categorical sampling operator for Ascend NPU."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import spec_step_seed

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# Hierarchical sampling: prepare 8K coarse-block masses once, then sample
# from one 1K fine block. The two granularities are tuned independently.
_COARSE_BLOCK_SIZE = 8192
_FINE_BLOCK_SIZE = 1024
_NUM_FINE_BLOCKS = _COARSE_BLOCK_SIZE // _FINE_BLOCK_SIZE

# Token-level selection inside the 1K fine block: tl.cumsum lowers to a serial
# per-lane chain on AIV (~68us for 1024 lanes, measured), so the crossing is
# located hierarchically instead — select the 128-lane sub-block from the
# sub-mass prefixes, then scan inside it (~8us total).
_NUM_SUB_BLOCKS = 8
_SUB_BLOCK_SIZE = _FINE_BLOCK_SIZE // _NUM_SUB_BLOCKS

# Fused single-kernel path (one launch, one alloc per call). The fused kernel
# keeps the per-token hierarchical stats in registers instead of global
# workspaces, so NUM_BLOCKS is compile-time specialized (bounded, see
# _FUSED_MAX_NUM_BLOCKS).
# 64 blocks = vocab <= 512K. Larger vocabularies use the two-kernel path to
# bound per-token register/UB usage and avoid the measured small-batch regression.
_FUSED_MAX_NUM_BLOCKS = 64


def _get_vectorcore_num() -> int:
    try:
        return int(get_vectorcore_num())
    except AssertionError:
        init_device_properties_triton()
        return int(get_vectorcore_num())


# Stage 1: scan logits and build hierarchical probability-mass metadata.
# Stage 2: select coarse/fine blocks from metadata and sample one token.
@triton.jit(
    do_not_specialize=[
        "block_argmax_stride",
        "block_max_stride",
        "block_mass_stride",
        "fine_mass_stride_0",
        "fine_mass_stride_1",
        "logits_cache_stride_0",
        "logits_cache_stride_1",
        "logits_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _categorical_prepare_mass_kernel(
    block_argmax_ptr,
    block_argmax_stride,
    block_max_ptr,
    block_max_stride,
    block_mass_ptr,
    block_mass_stride,
    fine_mass_ptr,
    fine_mass_stride_0,
    fine_mass_stride_1,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temp_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
):
    worker_id = tl.program_id(0).to(tl.int64)
    num_workers = tl.num_programs(0).to(tl.int64)
    num_tokens_i64 = num_tokens.to(tl.int64)
    num_blocks_i64 = num_blocks.to(tl.int64)
    total_tasks = num_tokens_i64 * num_blocks_i64
    tasks_per_worker = total_tasks // num_workers
    extra_tasks = total_tasks % num_workers
    task_start = worker_id * tasks_per_worker + tl.minimum(worker_id, extra_tasks)
    task_count = tasks_per_worker + (worker_id < extra_tasks)
    lanes = tl.arange(0, COARSE_BLOCK_SIZE)
    fine_block_ids = tl.arange(0, NUM_FINE_BLOCKS)

    for task_idx in tl.range(task_start, task_start + task_count):
        token_idx = task_idx // num_blocks_i64
        block_idx = task_idx - token_idx * num_blocks_i64
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)

        offsets = block_idx * COARSE_BLOCK_SIZE + lanes
        mask = offsets < vocab_size
        logits = tl.load(logits_ptr + token_idx * logits_stride + offsets, mask=mask, other=float("-inf")).to(
            tl.float32
        )

        if logits_cache_ptr is not None:
            if logits_cache_col_ptr is not None:
                if PER_TOKEN_COL:
                    col = tl.load(logits_cache_col_ptr + token_idx)
                else:
                    col = tl.load(logits_cache_col_ptr)
            else:
                col = 0
            tl.store(
                logits_cache_ptr + req_state_idx * logits_cache_stride_0 + col * logits_cache_stride_1 + offsets,
                logits,
                mask=mask & is_valid_req,
            )

        if temp != 0.0 and APPLY_TEMPERATURE:
            logits = logits / temp

        block_max, block_argmax = tl.max(logits, axis=0, return_indices=True)
        has_mass = block_max > float("-inf")
        safe_block_max = tl.where(has_mass, block_max, 0.0)

        weights = tl.where(mask & (temp != 0.0) & has_mass, tl.exp(logits - safe_block_max), 0.0)
        weights_2d = tl.reshape(weights, (NUM_FINE_BLOCKS, FINE_BLOCK_SIZE))
        fine_mass_values = tl.sum(weights_2d, axis=1)
        block_mass = tl.sum(fine_mass_values, axis=0)

        tl.store(
            block_argmax_ptr + token_idx * block_argmax_stride + block_idx,
            block_idx * COARSE_BLOCK_SIZE + block_argmax,
        )
        tl.store(block_max_ptr + token_idx * block_max_stride + block_idx, block_max)
        tl.store(block_mass_ptr + token_idx * block_mass_stride + block_idx, block_mass)
        tl.store(
            fine_mass_ptr + token_idx * fine_mass_stride_0 + block_idx * fine_mass_stride_1 + fine_block_ids,
            fine_mass_values,
        )


@triton.jit(
    do_not_specialize=[
        "block_argmax_stride",
        "block_max_stride",
        "block_mass_stride",
        "fine_mass_stride_0",
        "fine_mass_stride_1",
        "logits_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _categorical_sample_kernel(
    sampled_ptr,
    block_argmax_ptr,
    block_argmax_stride,
    block_max_ptr,
    block_max_stride,
    block_mass_ptr,
    block_mass_stride,
    fine_mass_ptr,
    fine_mass_stride_0,
    fine_mass_stride_1,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    seeds_ptr,
    draft_step_ptr,
    pos_ptr,
    temp_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    NUM_SUB_BLOCKS: tl.constexpr,
    SUB_BLOCK_SIZE: tl.constexpr,
    PADDED_NUM_BLOCKS: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
):
    worker_id = tl.program_id(0).to(tl.int64)
    num_workers = tl.num_programs(0).to(tl.int64)
    num_tokens_i64 = num_tokens.to(tl.int64)
    tokens_per_worker = num_tokens_i64 // num_workers
    extra_tokens = num_tokens_i64 % num_workers
    token_start = worker_id * tokens_per_worker + tl.minimum(worker_id, extra_tokens)
    token_count = tokens_per_worker + (worker_id < extra_tokens)

    for token_idx in tl.range(token_start, token_start + token_count):
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)
        is_random = temp != 0.0

        block_ids = tl.arange(0, PADDED_NUM_BLOCKS)
        valid_block_mask = block_ids < num_blocks
        block_max = tl.load(
            block_max_ptr + token_idx * block_max_stride + block_ids,
            mask=valid_block_mask,
            other=float("-inf"),
        ).to(tl.float32)
        greedy_block = tl.argmax(block_max, axis=0)
        greedy_token = tl.load(block_argmax_ptr + token_idx * block_argmax_stride + greedy_block)

        stored_mass = tl.load(
            block_mass_ptr + token_idx * block_mass_stride + block_ids,
            mask=valid_block_mask & is_random,
            other=0.0,
        ).to(tl.float32)
        global_max = tl.max(
            tl.where(valid_block_mask & is_random, block_max, float("-inf")),
            axis=0,
        )
        safe_global_max = tl.where(global_max > float("-inf"), global_max, 0.0)
        block_mass = stored_mass * tl.exp(block_max - safe_global_max)
        block_mass = tl.where(valid_block_mask & is_random, block_mass, 0.0)
        total_mass = tl.sum(block_mass, axis=0)
        has_total_mass = total_mass > 0.0

        seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req & is_random, other=0)
        position = tl.load(pos_ptr + token_idx).to(tl.int32)
        if IS_DRAFTING:
            DRAFT_NOISE_SALT: tl.constexpr = 1 << 30
            position += DRAFT_NOISE_SALT
            if draft_step_ptr is not None:
                step = tl.load(draft_step_ptr + token_idx) if PER_TOKEN_COL else tl.load(draft_step_ptr)
                seed = spec_step_seed(seed, step)
        uniform = tl.max(
            tl.rand(tl.randint(seed, position), tl.arange(0, 1)).to(tl.float32),
            axis=0,
        )
        threshold = uniform * total_mass

        block_prefix = tl.cumsum(block_mass, axis=0)
        candidate_blocks = tl.where(
            (block_prefix > threshold) & valid_block_mask & has_total_mass,
            block_ids,
            PADDED_NUM_BLOCKS,
        )
        # The first strict crossing at each level has positive mass (a
        # zero-mass prefix cannot cross before its predecessor), but FP32
        # rounding of the residual threshold can erase the final crossing
        # when uniform ~ 1. Fall back to the last positive-mass candidate rather
        # than the last valid one, so the sampled id stays in-support and
        # in-vocabulary even when no prefix strictly crosses.
        min_cand_block = tl.min(candidate_blocks, axis=0)
        fallback_block = tl.max(
            tl.where(valid_block_mask & (block_mass > 0.0), block_ids, 0),
            axis=0,
        )
        selected_block = tl.where(min_cand_block < PADDED_NUM_BLOCKS, min_cand_block, fallback_block)
        prefix_before_block = tl.sum(
            tl.where(valid_block_mask & (block_ids < selected_block), block_mass, 0.0),
            axis=0,
        )
        block_threshold = tl.maximum(threshold - prefix_before_block, 0.0)

        # Use prepared 1K fine-block masses to avoid rescanning the selected 8K block.
        fine_block_ids = tl.arange(0, NUM_FINE_BLOCKS)
        stored_fine_mass = tl.load(
            fine_mass_ptr + token_idx * fine_mass_stride_0 + selected_block * fine_mass_stride_1 + fine_block_ids,
            mask=is_random & has_total_mass,
            other=0.0,
        ).to(tl.float32)
        selected_block_max = tl.load(block_max_ptr + token_idx * block_max_stride + selected_block).to(tl.float32)
        block_scale = tl.exp(selected_block_max - safe_global_max)
        fine_mass_values = tl.where(
            is_random & has_total_mass,
            stored_fine_mass * block_scale,
            0.0,
        )
        fine_prefix = tl.cumsum(fine_mass_values, axis=0)
        candidate_fine_blocks = tl.where(
            (fine_prefix > block_threshold) & is_random & has_total_mass,
            fine_block_ids,
            NUM_FINE_BLOCKS,
        )
        min_cand_fine = tl.min(candidate_fine_blocks, axis=0)
        fallback_fine = tl.max(
            tl.where(fine_mass_values > 0.0, fine_block_ids, 0),
            axis=0,
        )
        selected_fine_block = tl.where(min_cand_fine < NUM_FINE_BLOCKS, min_cand_fine, fallback_fine)
        prefix_before_fine = tl.sum(
            tl.where(fine_block_ids < selected_fine_block, fine_mass_values, 0.0),
            axis=0,
        )
        token_threshold = tl.maximum(block_threshold - prefix_before_fine, 0.0)

        fine_offsets = tl.arange(0, FINE_BLOCK_SIZE)
        fine_base = selected_block * COARSE_BLOCK_SIZE + selected_fine_block * FINE_BLOCK_SIZE
        token_ids = fine_base + fine_offsets
        token_mask = token_ids < vocab_size
        active_token_mask = token_mask & is_random & has_total_mass
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + token_ids, mask=active_token_mask, other=float("-inf")
        ).to(tl.float32)
        if APPLY_TEMPERATURE:
            safe_temp = tl.where(is_random, temp, 1.0)
            logits = logits / safe_temp

        token_mass = tl.where(
            active_token_mask,
            tl.exp(logits - safe_global_max),
            0.0,
        )
        fallback_offset = tl.max(
            tl.where(token_mask & (token_mass > 0.0), fine_offsets, 0),
            axis=0,
        )
        # Two-level crossing search; see NUM_SUB_BLOCKS. FP32 residual
        # rounding can erase the final strict lane crossing when uniform ~ 1;
        # the lane-level fallback below then returns the last positive-mass
        # offset instead of an out-of-vocabulary id such as 7 * 128 + 128.
        mass_2d = tl.reshape(token_mass, (NUM_SUB_BLOCKS, SUB_BLOCK_SIZE))
        sub_mass = tl.sum(mass_2d, axis=1)
        sub_ids = tl.arange(0, NUM_SUB_BLOCKS)
        sub_prefix = tl.cumsum(sub_mass, axis=0)
        candidate_sub = tl.where(sub_prefix > token_threshold, sub_ids, NUM_SUB_BLOCKS)
        selected_sub = tl.minimum(tl.min(candidate_sub, axis=0), NUM_SUB_BLOCKS - 1)
        prefix_before_sub = tl.sum(tl.where(sub_ids < selected_sub, sub_mass, 0.0), axis=0)
        sub_threshold = tl.maximum(token_threshold - prefix_before_sub, 0.0)
        sub_token_mass = tl.sum(tl.where(sub_ids[:, None] == selected_sub, mass_2d, 0.0), axis=0)
        sub_lane_prefix = tl.cumsum(sub_token_mass, axis=0)
        lane_ids = tl.arange(0, SUB_BLOCK_SIZE)
        selected_lane = tl.min(
            tl.where(sub_lane_prefix > sub_threshold, lane_ids, SUB_BLOCK_SIZE),
            axis=0,
        )
        # The fallback test stays at lane level, as in the original flat
        # scan: a sub-block-level test would miss the case where the winning
        # sub-block has no strict lane crossing.
        selected_offset = tl.where(
            selected_lane < SUB_BLOCK_SIZE,
            selected_sub * SUB_BLOCK_SIZE + selected_lane,
            fallback_offset,
        )
        categorical_token = tl.minimum(fine_base + selected_offset, vocab_size - 1)
        categorical_token = tl.where(has_total_mass, categorical_token, greedy_token)
        sampled_token = tl.where(is_random, categorical_token, greedy_token)
        tl.store(sampled_ptr + token_idx, sampled_token)


# Fused single-kernel path: one program per token (grid-stride). Stage 1 scans
# the whole row and builds the hierarchical stats in registers; stage 2 runs
# the same coarse/fine/token selection as the two-kernel path. This exists
# because triton has no grid-wide barrier, so prepare/sample cannot share one
# kernel unless each token's dependency chain closes inside a single program.
# The win is host-side: 2 launches + 6 workspace allocs collapse to
# 1 launch + 1 alloc; the random stream (tl.rand(tl.randint(seed, pos), 1)
# once per token) is kept identical to the two-kernel path so outputs align
# token-for-token under the same seed.
@triton.jit(
    do_not_specialize=[
        "logits_cache_stride_0",
        "logits_cache_stride_1",
        "logits_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _fused_sample_kernel(
    sampled_ptr,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    NUM_SUB_BLOCKS: tl.constexpr,
    SUB_BLOCK_SIZE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
):
    num_programs = tl.num_programs(0).to(tl.int64)
    num_tokens_i64 = num_tokens.to(tl.int64)
    num_blocks_i64 = num_blocks.to(tl.int64)
    block_ids = tl.arange(0, NUM_BLOCKS)
    valid_block_mask = block_ids < num_blocks_i64
    fine_block_ids = tl.arange(0, NUM_FINE_BLOCKS)

    for token_idx in tl.range(tl.program_id(0).to(tl.int64), num_tokens_i64, num_programs):
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)
        is_random = temp != 0.0

        # ---- stage 1: single scan of the row (prepare logic, registers) ----
        cache_col = 0
        if logits_cache_ptr is not None:
            if logits_cache_col_ptr is not None:
                if PER_TOKEN_COL:
                    cache_col = tl.load(logits_cache_col_ptr + token_idx).to(tl.int64)
                else:
                    cache_col = tl.load(logits_cache_col_ptr).to(tl.int64)

        block_max_v = tl.full((NUM_BLOCKS,), float("-inf"), tl.float32)
        block_argmax_v = tl.zeros((NUM_BLOCKS,), tl.int64)
        fine_mass_v = tl.zeros((NUM_BLOCKS, NUM_FINE_BLOCKS), tl.float32)

        # Plain scan: a software-pipelined double buffer here was measured to
        # be worthless (~2us) and costs a full extra 8K fp32 UB buffer, which
        # tips the heavier variants (temperature/cache) over the 192KB UB
        # limit, so blocks are loaded straight in the loop.
        chunk_ids = tl.arange(0, COARSE_BLOCK_SIZE)

        for b in tl.range(0, num_blocks_i64):
            base = b * COARSE_BLOCK_SIZE
            offsets = base + chunk_ids
            mask = offsets < vocab_size
            logits = tl.load(
                logits_ptr + token_idx * logits_stride + offsets,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)

            if logits_cache_ptr is not None:
                tl.store(
                    logits_cache_ptr
                    + req_state_idx * logits_cache_stride_0
                    + cache_col * logits_cache_stride_1
                    + offsets,
                    logits,
                    mask=mask & is_valid_req,
                )

            if APPLY_TEMPERATURE:
                safe_temp = tl.where(is_random, temp, 1.0)
                logits = logits / safe_temp

            block_max, block_argmax = tl.max(logits, axis=0, return_indices=True)
            has_mass = block_max > float("-inf")
            safe_block_max = tl.where(has_mass, block_max, 0.0)
            weights = tl.where(mask & is_random & has_mass, tl.exp(logits - safe_block_max), 0.0)
            weights_2d = tl.reshape(weights, (NUM_FINE_BLOCKS, FINE_BLOCK_SIZE))
            fine_mass_values = tl.sum(weights_2d, axis=1)
            sel = block_ids == b
            block_max_v = tl.where(sel, block_max, block_max_v)
            block_argmax_v = tl.where(sel, (base + block_argmax).to(tl.int64), block_argmax_v)
            fine_mass_v = tl.where(sel[:, None], fine_mass_values[None, :], fine_mass_v)

        # ---- stage 2: selection (sample logic, data stays in registers) ----
        # block_mass is derivable from fine_mass, so no separate workspace.
        block_mass_v = tl.sum(fine_mass_v, axis=1)
        greedy_block = tl.argmax(block_max_v, axis=0)
        greedy_token = tl.sum(tl.where(block_ids == greedy_block, block_argmax_v, 0), axis=0)

        stored_mass = tl.where(valid_block_mask & is_random, block_mass_v, 0.0)
        global_max = tl.max(
            tl.where(valid_block_mask & is_random, block_max_v, float("-inf")),
            axis=0,
        )
        safe_global_max = tl.where(global_max > float("-inf"), global_max, 0.0)
        block_mass = stored_mass * tl.exp(block_max_v - safe_global_max)
        block_mass = tl.where(valid_block_mask & is_random, block_mass, 0.0)
        total_mass = tl.sum(block_mass, axis=0)
        has_total_mass = total_mass > 0.0

        seed = tl.load(seeds_ptr + req_state_idx, mask=is_valid_req & is_random, other=0)
        position = tl.load(pos_ptr + token_idx).to(tl.int32)
        if IS_DRAFTING:
            DRAFT_NOISE_SALT: tl.constexpr = 1 << 30
            position += DRAFT_NOISE_SALT
            # The dispatch binds the draft step only when the logits cache is
            # present, mirroring the two-kernel path's draft_step_ptr.
            if logits_cache_col_ptr is not None:
                step = tl.load(logits_cache_col_ptr + token_idx) if PER_TOKEN_COL else tl.load(logits_cache_col_ptr)
                seed = spec_step_seed(seed, step)
        uniform = tl.max(
            tl.rand(tl.randint(seed, position), tl.arange(0, 1)).to(tl.float32),
            axis=0,
        )
        threshold = uniform * total_mass

        block_prefix = tl.cumsum(block_mass, axis=0)
        candidate_blocks = tl.where(
            (block_prefix > threshold) & valid_block_mask & has_total_mass,
            block_ids,
            NUM_BLOCKS,
        )
        # Same last-positive-mass fallback as the two-kernel path: FP32 residual
        # rounding can erase the final strict crossing when uniform ~ 1.
        min_cand_block = tl.min(candidate_blocks, axis=0)
        fallback_block = tl.max(
            tl.where(valid_block_mask & (block_mass > 0.0), block_ids, 0),
            axis=0,
        )
        selected_block = tl.where(min_cand_block < NUM_BLOCKS, min_cand_block, fallback_block)
        prefix_before_block = tl.sum(
            tl.where(valid_block_mask & (block_ids < selected_block), block_mass, 0.0),
            axis=0,
        )
        block_threshold = tl.maximum(threshold - prefix_before_block, 0.0)

        stored_fine_mass = tl.sum(
            tl.where(block_ids[:, None] == selected_block, fine_mass_v, 0.0),
            axis=0,
        )
        selected_block_max = tl.sum(tl.where(block_ids == selected_block, block_max_v, 0.0), axis=0)
        block_scale = tl.exp(selected_block_max - safe_global_max)
        fine_mass_values = tl.where(
            is_random & has_total_mass,
            stored_fine_mass * block_scale,
            0.0,
        )
        fine_prefix = tl.cumsum(fine_mass_values, axis=0)
        candidate_fine_blocks = tl.where(
            (fine_prefix > block_threshold) & is_random & has_total_mass,
            fine_block_ids,
            NUM_FINE_BLOCKS,
        )
        min_cand_fine = tl.min(candidate_fine_blocks, axis=0)
        fallback_fine = tl.max(tl.where(fine_mass_values > 0.0, fine_block_ids, 0), axis=0)
        selected_fine_block = tl.where(min_cand_fine < NUM_FINE_BLOCKS, min_cand_fine, fallback_fine)
        prefix_before_fine = tl.sum(
            tl.where(fine_block_ids < selected_fine_block, fine_mass_values, 0.0),
            axis=0,
        )
        token_threshold = tl.maximum(block_threshold - prefix_before_fine, 0.0)

        fine_offsets = tl.arange(0, FINE_BLOCK_SIZE)
        fine_base = selected_block * COARSE_BLOCK_SIZE + selected_fine_block * FINE_BLOCK_SIZE
        token_ids = fine_base + fine_offsets
        token_mask = token_ids < vocab_size
        active_token_mask = token_mask & is_random & has_total_mass
        logits = tl.load(
            logits_ptr + token_idx * logits_stride + token_ids, mask=active_token_mask, other=float("-inf")
        ).to(tl.float32)
        if APPLY_TEMPERATURE:
            safe_temp = tl.where(is_random, temp, 1.0)
            logits = logits / safe_temp

        token_mass = tl.where(
            active_token_mask,
            tl.exp(logits - safe_global_max),
            0.0,
        )
        fallback_offset = tl.max(
            tl.where(token_mask & (token_mass > 0.0), fine_offsets, 0),
            axis=0,
        )
        # Two-level crossing search; see NUM_SUB_BLOCKS. FP32 residual
        # rounding can erase the final strict lane crossing when uniform ~ 1;
        # the lane-level fallback below then returns the last positive-mass
        # offset instead of an out-of-vocabulary id such as 7 * 128 + 128.
        mass_2d = tl.reshape(token_mass, (NUM_SUB_BLOCKS, SUB_BLOCK_SIZE))
        sub_mass = tl.sum(mass_2d, axis=1)
        sub_ids = tl.arange(0, NUM_SUB_BLOCKS)
        sub_prefix = tl.cumsum(sub_mass, axis=0)
        candidate_sub = tl.where(sub_prefix > token_threshold, sub_ids, NUM_SUB_BLOCKS)
        selected_sub = tl.minimum(tl.min(candidate_sub, axis=0), NUM_SUB_BLOCKS - 1)
        prefix_before_sub = tl.sum(tl.where(sub_ids < selected_sub, sub_mass, 0.0), axis=0)
        sub_threshold = tl.maximum(token_threshold - prefix_before_sub, 0.0)
        sub_token_mass = tl.sum(tl.where(sub_ids[:, None] == selected_sub, mass_2d, 0.0), axis=0)
        sub_lane_prefix = tl.cumsum(sub_token_mass, axis=0)
        lane_ids = tl.arange(0, SUB_BLOCK_SIZE)
        selected_lane = tl.min(
            tl.where(sub_lane_prefix > sub_threshold, lane_ids, SUB_BLOCK_SIZE),
            axis=0,
        )
        # The fallback test stays at lane level, as in the original flat
        # scan: a sub-block-level test would miss the case where the winning
        # sub-block has no strict lane crossing.
        selected_offset = tl.where(
            selected_lane < SUB_BLOCK_SIZE,
            selected_sub * SUB_BLOCK_SIZE + selected_lane,
            fallback_offset,
        )
        categorical_token = tl.minimum(fine_base + selected_offset, vocab_size - 1)
        categorical_token = tl.where(has_total_mass, categorical_token, greedy_token)
        sampled_token = tl.where(is_random, categorical_token, greedy_token)
        tl.store(sampled_ptr + token_idx, sampled_token)


@triton.jit(
    do_not_specialize=[
        "logits_cache_stride_0",
        "logits_cache_stride_1",
        "logits_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _fused_sample_greedy_kernel(
    sampled_ptr,
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    logits_cache_ptr,
    logits_cache_stride_0,
    logits_cache_stride_1,
    logits_cache_col_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    NUM_SUB_BLOCKS: tl.constexpr,
    SUB_BLOCK_SIZE: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    APPLY_TEMPERATURE: tl.constexpr,
    IS_DRAFTING: tl.constexpr,
    PER_TOKEN_COL: tl.constexpr,
):
    # One program owns one row. Random rows reuse the existing fused sampler.
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    is_valid_req = req_state_idx >= 0
    temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)

    if temp != 0.0:
        _fused_sample_kernel(
            sampled_ptr,
            logits_ptr,
            logits_stride,
            expanded_idx_mapping_ptr,
            temp_ptr,
            seeds_ptr,
            pos_ptr,
            logits_cache_ptr,
            logits_cache_stride_0,
            logits_cache_stride_1,
            logits_cache_col_ptr,
            num_tokens,
            vocab_size,
            num_blocks,
            COARSE_BLOCK_SIZE,
            FINE_BLOCK_SIZE,
            NUM_FINE_BLOCKS,
            NUM_SUB_BLOCKS,
            SUB_BLOCK_SIZE,
            NUM_BLOCKS,
            APPLY_TEMPERATURE,
            IS_DRAFTING,
            PER_TOKEN_COL,
        )
    else:
        cache_col = 0
        if logits_cache_ptr is not None:
            if logits_cache_col_ptr is not None:
                if PER_TOKEN_COL:
                    cache_col = tl.load(logits_cache_col_ptr + token_idx).to(tl.int64)
                else:
                    cache_col = tl.load(logits_cache_col_ptr).to(tl.int64)
        block_ids = tl.arange(0, NUM_BLOCKS)
        block_max_v = tl.full((NUM_BLOCKS,), float("-inf"), tl.float32)
        block_argmax_v = tl.zeros((NUM_BLOCKS,), tl.int64)
        chunk_ids = tl.arange(0, COARSE_BLOCK_SIZE)
        for b in tl.range(0, num_blocks.to(tl.int64)):
            base = b * COARSE_BLOCK_SIZE
            offsets = base + chunk_ids
            mask = offsets < vocab_size
            logits = tl.load(
                logits_ptr + token_idx * logits_stride + offsets,
                mask=mask,
                other=float("-inf"),
            ).to(tl.float32)
            if logits_cache_ptr is not None:
                tl.store(
                    logits_cache_ptr
                    + req_state_idx * logits_cache_stride_0
                    + cache_col * logits_cache_stride_1
                    + offsets,
                    logits,
                    mask=mask & is_valid_req,
                )
            block_max, block_argmax = tl.max(logits, axis=0, return_indices=True)
            sel = block_ids == b
            block_max_v = tl.where(sel, block_max, block_max_v)
            block_argmax_v = tl.where(sel, (base + block_argmax).to(tl.int64), block_argmax_v)
        greedy_block = tl.argmax(block_max_v, axis=0)
        greedy_token = tl.sum(tl.where(block_ids == greedy_block, block_argmax_v, 0), axis=0)
        tl.store(sampled_ptr + token_idx, greedy_token)


class FusedGreedyCategoricalKernel(AscendTritonJitKernel["FusedGreedyCategoricalKernel.CompileKey"]):
    kernel = _fused_sample_greedy_kernel

    @dataclass(frozen=True)
    class CompileKey:
        num_blocks: int
        apply_temperature: bool
        is_drafting: bool
        cache_kind: str
        mapping_dtype: torch.dtype
        pos_dtype: torch.dtype

    def dispatch(
        self,
        *,
        num_blocks: int,
        apply_temperature: bool,
        is_drafting: bool,
        cache_kind: str,
        mapping_dtype: torch.dtype,
        pos_dtype: torch.dtype,
    ) -> CompileKey:
        return self.CompileKey(
            num_blocks=num_blocks,
            apply_temperature=apply_temperature,
            is_drafting=is_drafting,
            cache_kind=cache_kind,
            mapping_dtype=mapping_dtype,
            pos_dtype=pos_dtype,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        configs = [vllm_config.model_config]
        speculative_config = getattr(vllm_config, "speculative_config", None)
        draft_config = getattr(speculative_config, "draft_model_config", None)
        if draft_config is not None:
            configs.append(draft_config)
        block_counts = set()
        for config in configs:
            vocab_size = config.get_vocab_size()
            if vocab_size > 0:
                blocks = triton.next_power_of_2(triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE))
                if blocks <= _FUSED_MAX_NUM_BLOCKS:
                    block_counts.add(blocks)
        # Cache and drafting variants are only used with speculative decoding.
        drafting_values = (False, True) if speculative_config is not None else (False,)
        cache_kinds = ("none", "cache", "scalar", "vector") if speculative_config is not None else ("none",)
        # Pointer types and None arguments also specialize Triton kernels.
        return [
            self.dispatch(
                num_blocks=blocks,
                apply_temperature=apply_temperature,
                is_drafting=is_drafting,
                cache_kind=cache_kind,
                mapping_dtype=mapping_dtype,
                pos_dtype=pos_dtype,
            )
            for blocks, apply_temperature, is_drafting, cache_kind, mapping_dtype, pos_dtype in product(
                sorted(block_counts),
                (False, True),
                drafting_values,
                cache_kinds,
                (torch.int32, torch.int64),
                (torch.int32, torch.int64),
            )
        ]

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        vocab_size = compile_key.num_blocks * _COARSE_BLOCK_SIZE
        cache_kind = compile_key.cache_kind
        cache = TritonWarmupTensor(torch.float32, shape=(1, 1, vocab_size)) if cache_kind != "none" else None
        col = None
        if cache_kind in ("scalar", "vector"):
            col = TritonWarmupTensor(torch.int32, shape=() if cache_kind == "scalar" else (1,))
        return dict(
            sampled_ptr=TritonWarmupTensor(torch.int64),
            logits_ptr=TritonWarmupTensor(torch.float32, shape=(1, vocab_size)),
            expanded_idx_mapping_ptr=TritonWarmupTensor(compile_key.mapping_dtype),
            temp_ptr=TritonWarmupTensor(torch.float32),
            seeds_ptr=TritonWarmupTensor(torch.int64),
            pos_ptr=TritonWarmupTensor(compile_key.pos_dtype),
            logits_cache_ptr=cache,
            logits_cache_col_ptr=col,
            num_tokens=1,
            vocab_size=vocab_size,
            num_blocks=compile_key.num_blocks,
            padded_num_blocks=compile_key.num_blocks,
            apply_temperature=compile_key.apply_temperature,
            is_drafting=compile_key.is_drafting,
            per_token_col=cache_kind == "vector",
        )

    @kernel_launcher
    def __call__(
        self,
        sampled_ptr,
        logits_ptr,
        expanded_idx_mapping_ptr,
        temp_ptr,
        seeds_ptr,
        pos_ptr,
        logits_cache_ptr,
        logits_cache_col_ptr,
        num_tokens,
        vocab_size,
        num_blocks,
        padded_num_blocks,
        apply_temperature,
        is_drafting,
        per_token_col,
    ) -> LaunchSpec:
        return (num_tokens,), dict(
            logits_stride=logits_ptr.stride(0),
            logits_cache_stride_0=logits_cache_ptr.stride(0) if logits_cache_ptr is not None else 0,
            logits_cache_stride_1=logits_cache_ptr.stride(1) if logits_cache_ptr is not None else 0,
            COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
            FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
            NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
            NUM_SUB_BLOCKS=_NUM_SUB_BLOCKS,
            SUB_BLOCK_SIZE=_SUB_BLOCK_SIZE,
            NUM_BLOCKS=padded_num_blocks,
            APPLY_TEMPERATURE=apply_temperature,
            IS_DRAFTING=is_drafting,
            PER_TOKEN_COL=per_token_col,
        )


_FUSED_GREEDY_CATEGORICAL_KERNEL = FusedGreedyCategoricalKernel()


def register_fused_greedy_categorical_warmup(vllm_config: Any) -> None:
    if get_current_hardware_profile().supports(HardwareCapability.FUSED_CATEGORICAL_SKIP_GREEDY_MASS):
        _FUSED_GREEDY_CATEGORICAL_KERNEL.register_warmup(vllm_config)


def _categorical_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    *,
    is_drafting: bool = False,
) -> torch.Tensor:
    """Sample token ids from logits with categorical sampling.

    This internal entry keeps the v0.28 positional argument order. On newer
    vLLM versions the public wrapper exposes `is_drafting` immediately after
    `apply_temperature`, matching the upstream gumbel_sample contract.
    """
    if use_fp64:
        raise NotImplementedError("FP64 categorical sampling is not supported on NPU.")

    expanded_idx_mapping = expanded_idx_mapping.contiguous()
    pos = pos.contiguous()
    if logits_cache_col is not None:
        logits_cache_col = logits_cache_col.contiguous()

    num_tokens, vocab_size = logits.shape
    if logits_cache is not None:
        assert logits_cache.size(-1) >= vocab_size, (
            f"draft logits cache vocab dim ({logits_cache.size(-1)}) is narrower "
            f"than the sampled logits ({vocab_size}). Cached logits would be truncated."
        )
    if num_tokens == 0:
        return torch.empty(0, dtype=torch.int64, device=logits.device)

    num_blocks_f = triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE)
    padded_f = triton.next_power_of_2(num_blocks_f)
    # Fusion is enabled only on validated hardware profiles. The vocabulary
    # bound limits compile-time per-token state; batch size does not restrict dispatch.
    vectorcore_num = _get_vectorcore_num()
    profile = get_current_hardware_profile()
    if profile.supports(HardwareCapability.FUSED_CATEGORICAL_SAMPLING) and padded_f <= _FUSED_MAX_NUM_BLOCKS:
        sampled = torch.empty(num_tokens, dtype=torch.int64, device=logits.device)
        grid = (min(vectorcore_num, num_tokens),)
        if (
            profile.supports(HardwareCapability.FUSED_CATEGORICAL_SKIP_GREEDY_MASS)
            and num_tokens <= vectorcore_num
            and logits.dtype == torch.float32
            and (logits_cache is None or logits_cache.dtype == torch.float32)
        ):
            draft_step = logits_cache_col if logits_cache is not None else None
            _FUSED_GREEDY_CATEGORICAL_KERNEL(
                sampled_ptr=sampled,
                logits_ptr=logits,
                expanded_idx_mapping_ptr=expanded_idx_mapping,
                temp_ptr=temperature,
                seeds_ptr=seed,
                pos_ptr=pos,
                logits_cache_ptr=logits_cache,
                logits_cache_col_ptr=draft_step,
                num_tokens=num_tokens,
                vocab_size=vocab_size,
                num_blocks=num_blocks_f,
                padded_num_blocks=padded_f,
                apply_temperature=apply_temperature,
                is_drafting=is_drafting,
                per_token_col=draft_step is not None and draft_step.dim() > 0,
            )
            return sampled
        # Mirror the two-kernel dispatch: the draft step is bound only when
        # the logits cache is present, so sampling is invariant to batch
        # size and path selection for cache-absent calls.
        draft_step = logits_cache_col if logits_cache is not None else None
        _fused_sample_kernel[grid](
            sampled,
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            temperature,
            seed,
            pos,
            logits_cache,
            logits_cache.stride(0) if logits_cache is not None else 0,
            logits_cache.stride(1) if logits_cache is not None else 0,
            draft_step,
            num_tokens,
            vocab_size,
            num_blocks_f,
            COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
            FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
            NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
            NUM_SUB_BLOCKS=_NUM_SUB_BLOCKS,
            SUB_BLOCK_SIZE=_SUB_BLOCK_SIZE,
            NUM_BLOCKS=padded_f,
            APPLY_TEMPERATURE=apply_temperature,
            IS_DRAFTING=is_drafting,
            PER_TOKEN_COL=draft_step is not None and draft_step.dim() > 0,
        )
        return sampled

    num_blocks = triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE)
    padded_num_blocks = triton.next_power_of_2(num_blocks)
    # Metadata produced once by the prepare kernel and consumed by the sample kernel.
    block_argmax_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.int64, device=logits.device)
    block_max_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=logits.device)
    block_mass_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=logits.device)
    fine_mass = torch.empty(num_tokens, num_blocks, _NUM_FINE_BLOCKS, dtype=torch.float32, device=logits.device)
    sampled = torch.empty(num_tokens, dtype=torch.int64, device=logits.device)
    per_token_col = logits_cache_col is not None and logits_cache_col.dim() > 0

    total_tasks = num_tokens * num_blocks
    num_workers = min(_get_vectorcore_num(), total_tasks)

    _categorical_prepare_mass_kernel[(num_workers,)](
        block_argmax_workspace,
        block_argmax_workspace.stride(0),
        block_max_workspace,
        block_max_workspace.stride(0),
        block_mass_workspace,
        block_mass_workspace.stride(0),
        fine_mass,
        fine_mass.stride(0),
        fine_mass.stride(1),
        logits_cache,
        logits_cache.stride(0) if logits_cache is not None else 0,
        logits_cache.stride(1) if logits_cache is not None else 0,
        logits_cache_col,
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        APPLY_TEMPERATURE=apply_temperature,
        PER_TOKEN_COL=per_token_col,
    )

    sample_workers = min(_get_vectorcore_num(), num_tokens)
    _categorical_sample_kernel[(sample_workers,)](
        sampled,
        block_argmax_workspace,
        block_argmax_workspace.stride(0),
        block_max_workspace,
        block_max_workspace.stride(0),
        block_mass_workspace,
        block_mass_workspace.stride(0),
        fine_mass,
        fine_mass.stride(0),
        fine_mass.stride(1),
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        seed,
        logits_cache_col if logits_cache is not None else None,
        pos,
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        NUM_SUB_BLOCKS=_NUM_SUB_BLOCKS,
        SUB_BLOCK_SIZE=_SUB_BLOCK_SIZE,
        PADDED_NUM_BLOCKS=padded_num_blocks,
        APPLY_TEMPERATURE=apply_temperature,
        IS_DRAFTING=is_drafting,
        PER_TOKEN_COL=per_token_col,
    )
    return sampled


categorical_sample: Callable[..., torch.Tensor]


def _categorical_sample_main(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    apply_temperature: bool,
    is_drafting: bool,
    logits_cache: torch.Tensor | None = None,
    logits_cache_col: torch.Tensor | None = None,
    use_fp64: bool = False,
    logits_cache_source: torch.Tensor | None = None,
    logits_cache_row_mapping: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    # Upstream may shard the logits cache across TP ranks and expose the
    # per-row mapping. The NPU kernels index the cache by request state and
    # support neither sharding nor a row mapping.
    if logits_cache_row_mapping is not None:
        raise NotImplementedError("Batch-sharded draft logits are not supported on NPU.")
    if logits_cache_source is not None:
        raise NotImplementedError("A separate draft-logits cache source is not supported on NPU.")
    if bias is not None:
        # DSpark main (#64476) may defer its Markov bias to the sampler. Match
        # the upstream logits-dtype rounding before temperature, sampling and
        # draft-cache writes; keep the caller's logits unchanged.
        logits = (logits.float() + bias.float()).to(logits.dtype)
    return _categorical_sample(
        logits,
        expanded_idx_mapping,
        temperature,
        seed,
        pos,
        apply_temperature,
        logits_cache,
        logits_cache_col,
        use_fp64,
        is_drafting=is_drafting,
    )


categorical_sample = _categorical_sample_main
