# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM's sample/watermark.py (vllm-project/vllm#68688).
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.sample.watermark import (
    _draft_skip_mask,
    _philox_candidate_words,
    _philox_context_state,
    _philox_gumbel_from_logits,
)


@triton.jit(do_not_specialize=["key_0_value", "key_1_value"])
def _philox_candidate_walk_kernel(
    scores_ptr,
    candidate_ptr,
    positions_ptr,
    req_indices_ptr,
    steps_ptr,
    temp_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    contexts_ptr,
    context_stride,
    skip_mask_ptr,
    enabled_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_lens_ptr,
    total_lens_ptr,
    prior_contexts_ptr,
    prior_contexts_stride_0,
    prior_contexts_stride_1,
    key_0_value,
    key_1_value,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CONTEXT_WIDTH: tl.constexpr,
    CONTEXT_BLOCK: tl.constexpr,
    NUM_SPECULATIVE_STEPS: tl.constexpr,
    MAX_HISTORY: tl.constexpr,
    INCLUDE_PROMPT: tl.constexpr,
    DEDUPLICATE: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0).to(tl.int64)
    req_idx = tl.load(req_indices_ptr + row).to(tl.int64)
    if req_idx < 0:
        return
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < TOP_K
    temp = tl.load(temp_ptr + req_idx).to(tl.float32)
    row_temperature = tl.where(temp == 0, 1.0, temp)
    seed = tl.load(seeds_ptr + req_idx)
    key_0 = key_0_value.to(tl.uint32)
    key_1 = key_1_value.to(tl.uint32)
    contexts_row_ptr = contexts_ptr + row * context_stride
    context_offsets = tl.arange(0, CONTEXT_BLOCK)
    previous = 0
    for step in range(NUM_STEPS):
        flat = row * NUM_STEPS + step
        candidate_base = flat * TOP_K
        raw_scores = tl.load(
            scores_ptr + (candidate_base + previous) * TOP_K + offsets,
            mask=mask,
            other=float("-inf"),
        ).to(tl.float32)
        candidates = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
        logits = raw_scores / row_temperature
        skip = _draft_skip_mask(
            row,
            contexts_ptr,
            context_stride,
            skip_mask_ptr,
            req_indices_ptr,
            steps_ptr + step,
            0,
            temp_ptr,
            enabled_ptr,
            all_token_ids_ptr,
            all_token_ids_stride,
            prompt_lens_ptr,
            total_lens_ptr,
            prior_contexts_ptr,
            prior_contexts_stride_0,
            prior_contexts_stride_1,
            CONTEXT_WIDTH=CONTEXT_WIDTH,
            NUM_SPECULATIVE_STEPS=NUM_SPECULATIVE_STEPS,
            MAX_HISTORY=MAX_HISTORY,
            INCLUDE_PROMPT=INCLUDE_PROMPT,
            DEDUPLICATE=DEDUPLICATE,
            BLOCKS_POW2=CONTEXT_BLOCK,
        )
        if skip:
            # The upstream host wrapper has already subtracted one from sample_pos.
            # Match Ascend's ordinary DFlash2 walk for opt-out and deduplicated rows.
            if temp == 0.0:
                is_nan = raw_scores != raw_scores
                values = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), raw_scores)
            else:
                position = tl.load(positions_ptr + flat) + _DRAFT_NOISE_SALT
                step_seed = spec_step_seed(seed, step)
                gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
                uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
                values = logits - tl.log(-_log1p_neg_stable(uniform))
                values = tl.where(values == values, values, -float("inf"))
            _, index = tl.max(tl.where(mask, values, -float("inf")), axis=0, return_indices=True)
            token = tl.load(candidate_ptr + candidate_base + index)
        else:
            state_0, state_1, state_2, state_3 = _philox_context_state(contexts_row_ptr, key_0, key_1, CONTEXT_WIDTH)
            word_0, word_1, word_2, word_3 = _philox_candidate_words(
                candidates >> 2, state_0, state_1, state_2, state_3, key_0, key_1
            )
            word_index = candidates & 3
            words = tl.where(
                word_index == 0,
                word_0,
                tl.where(word_index == 1, word_1, tl.where(word_index == 2, word_2, word_3)),
            )
            values = tl.where(mask, _philox_gumbel_from_logits(logits, words), float("-inf"))
            best = tl.max(values, axis=0)
            # The lowest tied token id, as the argmax over the dense vocabulary.
            token = tl.min(tl.where(mask & (values == best), candidates, 2**62), axis=0).to(tl.int64)
            index = tl.min(tl.where(mask & (candidates == token), offsets, BLOCK_K), axis=0)

        tl.store(realized_scores_ptr + candidate_base + offsets, raw_scores, mask=mask)
        tl.store(tokens_ptr + flat, token)
        previous = index

        context = tl.load(
            contexts_row_ptr + context_offsets + 1,
            mask=context_offsets < CONTEXT_WIDTH - 1,
            other=token,
        )
        tl.debug_barrier()
        tl.store(
            contexts_row_ptr + context_offsets,
            context,
            mask=context_offsets < CONTEXT_WIDTH,
        )
        tl.debug_barrier()
