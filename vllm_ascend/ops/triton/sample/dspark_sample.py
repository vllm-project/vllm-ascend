# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton DSpark Markov sampling operator for Ascend NPU."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sample.categorical_sample import (
    _COARSE_BLOCK_SIZE,
    _FINE_BLOCK_SIZE,
    _NUM_FINE_BLOCKS,
    _NUM_SUB_BLOCKS,
    _SUB_BLOCK_SIZE,
    _get_vectorcore_num,
    _prepare_block_mass,
    _sample_fine_block,
    _select_fine_block,
)


@triton.jit
def _load_logits(
    logits_ptr,
    logits_stride,
    bias_ptr,
    bias_stride,
    token_idx,
    offsets,
    mask,
    multiplier,
    soft_cap,
    SCATTER_DTYPE: tl.constexpr,
):
    logits = tl.load(logits_ptr + token_idx * logits_stride + offsets, mask=mask, other=float("-inf"))
    # Match DSpark's logits + bias rounding before caching or applying temperature.
    bias = tl.load(bias_ptr + token_idx * bias_stride + offsets, mask=mask, other=0.0)
    summed = logits.to(tl.float32) + bias.to(tl.float32)
    if logits.dtype == bias.dtype:
        summed = summed.to(logits.dtype)
    logits = summed.to(tl.float32)
    if multiplier is not None:
        logits = logits * multiplier
    if soft_cap is not None:
        # Use the vector-friendly tanh identity from vLLM's Triton decode attention.
        logits = soft_cap * (2.0 * tl.sigmoid(2.0 * (logits / soft_cap)) - 1.0)
        logits = tl.where(mask, logits, float("-inf"))
    if SCATTER_DTYPE is not None:
        # Even an identity draft-to-target scatter rounds to its buffer dtype.
        logits = logits.to(SCATTER_DTYPE)
    return logits.to(tl.float32)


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
        "idx_stride",
        "logits_stride",
        "bias_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _dspark_prepare_mass_kernel(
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
    bias_ptr,
    bias_stride,
    expanded_idx_mapping_ptr,
    idx_stride,
    temp_ptr,
    num_tokens,
    vocab_size,
    num_blocks,
    COARSE_BLOCK_SIZE: tl.constexpr,
    FINE_BLOCK_SIZE: tl.constexpr,
    NUM_FINE_BLOCKS: tl.constexpr,
    multiplier,
    soft_cap,
    SCATTER_DTYPE: tl.constexpr,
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
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx * idx_stride).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)

        offsets = block_idx * COARSE_BLOCK_SIZE + lanes
        mask = offsets < vocab_size
        logits = _load_logits(
            logits_ptr,
            logits_stride,
            bias_ptr,
            bias_stride,
            token_idx,
            offsets,
            mask,
            multiplier,
            soft_cap,
            SCATTER_DTYPE,
        )

        col = tl.load(logits_cache_col_ptr)
        tl.store(
            logits_cache_ptr + req_state_idx * logits_cache_stride_0 + col * logits_cache_stride_1 + offsets,
            logits,
            mask=mask & is_valid_req,
        )

        _prepare_block_mass(
            logits,
            temp,
            mask,
            token_idx,
            block_idx,
            fine_block_ids,
            block_argmax_ptr,
            block_argmax_stride,
            block_max_ptr,
            block_max_stride,
            block_mass_ptr,
            block_mass_stride,
            fine_mass_ptr,
            fine_mass_stride_0,
            fine_mass_stride_1,
            COARSE_BLOCK_SIZE,
            FINE_BLOCK_SIZE,
            NUM_FINE_BLOCKS,
            True,
        )


@triton.jit(
    do_not_specialize=[
        "sampled_stride",
        "embed_stride",
        "idx_stride",
        "pos_stride",
        "block_argmax_stride",
        "block_max_stride",
        "block_mass_stride",
        "fine_mass_stride_0",
        "fine_mass_stride_1",
        "logits_stride",
        "bias_stride",
        "num_tokens",
        "vocab_size",
        "num_blocks",
    ]
)
def _dspark_sample_kernel(
    sampled_ptr,
    sampled_stride,
    markov_w1_ptr,
    next_embed_ptr,
    embed_stride,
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
    bias_ptr,
    bias_stride,
    expanded_idx_mapping_ptr,
    idx_stride,
    seeds_ptr,
    draft_step_ptr,
    pos_ptr,
    pos_stride,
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
    multiplier,
    soft_cap,
    SCATTER_DTYPE: tl.constexpr,
    RANK: tl.constexpr,
):
    worker_id = tl.program_id(0).to(tl.int64)
    num_workers = tl.num_programs(0).to(tl.int64)
    num_tokens_i64 = num_tokens.to(tl.int64)
    tokens_per_worker = num_tokens_i64 // num_workers
    extra_tokens = num_tokens_i64 % num_workers
    token_start = worker_id * tokens_per_worker + tl.minimum(worker_id, extra_tokens)
    token_count = tokens_per_worker + (worker_id < extra_tokens)

    for token_idx in tl.range(token_start, token_start + token_count):
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx * idx_stride).to(tl.int64)
        is_valid_req = req_state_idx >= 0
        temp = tl.load(temp_ptr + req_state_idx, mask=is_valid_req, other=0.0).to(tl.float32)
        is_random = temp != 0.0

        position = tl.load(pos_ptr + token_idx * pos_stride).to(tl.int32) - 1
        fine_base, token_threshold, safe_global_max, greedy_token, has_total_mass = _select_fine_block(
            token_idx,
            req_state_idx,
            is_valid_req,
            is_random,
            position,
            seeds_ptr,
            draft_step_ptr,
            num_blocks,
            block_argmax_ptr,
            block_argmax_stride,
            block_max_ptr,
            block_max_stride,
            block_mass_ptr,
            block_mass_stride,
            fine_mass_ptr,
            fine_mass_stride_0,
            fine_mass_stride_1,
            PADDED_NUM_BLOCKS,
            COARSE_BLOCK_SIZE,
            FINE_BLOCK_SIZE,
            NUM_FINE_BLOCKS,
            True,
            False,
        )
        fine_offsets = tl.arange(0, FINE_BLOCK_SIZE)
        token_ids = fine_base + fine_offsets
        token_mask = token_ids < vocab_size
        active_token_mask = token_mask & is_random & has_total_mass
        logits = _load_logits(
            logits_ptr,
            logits_stride,
            bias_ptr,
            bias_stride,
            token_idx,
            token_ids,
            active_token_mask,
            multiplier,
            soft_cap,
            SCATTER_DTYPE,
        )
        sampled_token = _sample_fine_block(
            logits,
            temp,
            is_random,
            has_total_mass,
            active_token_mask,
            token_mask,
            fine_offsets,
            fine_base,
            token_threshold,
            safe_global_max,
            greedy_token,
            vocab_size,
            NUM_SUB_BLOCKS,
            SUB_BLOCK_SIZE,
            True,
        )
        tl.store(sampled_ptr + token_idx * sampled_stride, sampled_token)
        if next_embed_ptr is not None:
            cols = tl.arange(0, triton.next_power_of_2(RANK))
            embed = tl.load(
                markov_w1_ptr + sampled_token.to(tl.int64) * RANK + cols,
                mask=(cols < RANK) & (sampled_token < vocab_size),
                other=0.0,
            )
            tl.store(next_embed_ptr + token_idx * embed_stride + cols, embed, mask=cols < RANK)


def dspark_sample(
    logits: torch.Tensor,
    bias: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    logits_cache: torch.Tensor,
    logits_cache_col: torch.Tensor,
    sampled: torch.Tensor,
    markov_w1: torch.Tensor | None,
    next_embed: torch.Tensor | None,
    multiplier: float = 1.0,
    soft_cap: float | None = None,
    scatter_dtype: torch.dtype | None = None,
) -> None:
    """Write one draft column and optionally gather the next Markov input."""
    num_tokens, vocab_size = logits.shape
    assert bias.shape == logits.shape and bias.stride(-1) == 1
    assert logits_cache.size(-1) >= vocab_size
    if next_embed is not None:
        assert markov_w1 is not None and next_embed.shape[1] == markov_w1.shape[1]
    if num_tokens == 0:
        return
    # Keep the identity transform free of arithmetic without specializing on each scale.
    scale = None if multiplier == 1.0 else multiplier
    bias_stride = bias.stride(0)
    if scatter_dtype is not None:
        scatter_dtype = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16, torch.float32: tl.float32}[
            scatter_dtype
        ]
    num_blocks = triton.cdiv(vocab_size, _COARSE_BLOCK_SIZE)
    padded_num_blocks = triton.next_power_of_2(num_blocks)
    # Metadata produced once by the prepare kernel and consumed by the sample kernel.
    block_argmax_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.int64, device=logits.device)
    block_max_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=logits.device)
    block_mass_workspace = torch.empty(num_tokens, num_blocks, dtype=torch.float32, device=logits.device)
    fine_mass = torch.empty(num_tokens, num_blocks, _NUM_FINE_BLOCKS, dtype=torch.float32, device=logits.device)
    total_tasks = num_tokens * num_blocks
    num_workers = min(_get_vectorcore_num(), total_tasks)

    _dspark_prepare_mass_kernel[(num_workers,)](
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
        logits_cache.stride(0),
        logits_cache.stride(1),
        logits_cache_col,
        logits,
        logits.stride(0),
        bias,
        bias_stride,
        expanded_idx_mapping,
        expanded_idx_mapping.stride(0),
        temperature,
        num_tokens,
        vocab_size,
        num_blocks,
        COARSE_BLOCK_SIZE=_COARSE_BLOCK_SIZE,
        FINE_BLOCK_SIZE=_FINE_BLOCK_SIZE,
        NUM_FINE_BLOCKS=_NUM_FINE_BLOCKS,
        multiplier=scale,
        soft_cap=soft_cap,
        SCATTER_DTYPE=scatter_dtype,
    )

    sample_workers = min(_get_vectorcore_num(), num_tokens)
    _dspark_sample_kernel[(sample_workers,)](
        sampled,
        sampled.stride(0),
        markov_w1,
        next_embed,
        next_embed.stride(0) if next_embed is not None else 0,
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
        bias,
        bias_stride,
        expanded_idx_mapping,
        expanded_idx_mapping.stride(0),
        seed,
        logits_cache_col,
        pos,
        pos.stride(0),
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
        multiplier=scale,
        soft_cap=soft_cap,
        SCATTER_DTYPE=scatter_dtype,
        RANK=next_embed.shape[1] if next_embed is not None else 0,
    )
