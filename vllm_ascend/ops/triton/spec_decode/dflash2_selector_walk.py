# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused DFlash2 candidate edge scoring and sequential selector walk on Ascend."""

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32

_RANK_TILE = 128


@triton.jit(
    do_not_specialize=[
        "pred_stride_vocab",
        "succ_stride_vocab",
        "cand_stride_req",
        "cand_stride_step",
        "unary_stride_req",
        "unary_stride_step",
        "hidden_stride_req",
        "hidden_stride_step",
        "anchor_stride_req",
        "tokens_stride_req",
        "tokens_stride_step",
        "scores_stride_req",
        "scores_stride_step",
        "rank",
        "vocab_size",
    ]
)
def _dflash2_fused_score_walk_kernel(
    pred_table_ptr,
    succ_table_ptr,
    cand_ids_ptr,
    unary_ptr,
    hidden_ptr,
    anchor_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    pred_stride_vocab,
    succ_stride_vocab,
    cand_stride_req,
    cand_stride_step,
    unary_stride_req,
    unary_stride_step,
    hidden_stride_req,
    hidden_stride_step,
    anchor_stride_req,
    tokens_stride_req,
    tokens_stride_step,
    scores_stride_req,
    scores_stride_step,
    rank,
    vocab_size,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0).to(tl.int64)
    req_state = tl.load(req_state_ptr + row * NUM_STEPS).to(tl.int64)
    if req_state < 0:
        return

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < TOP_K
    max_vocab_id = tl.maximum(vocab_size - 1, 0).to(tl.int64)

    temperature = tl.load(temperature_ptr + req_state)
    seed = tl.load(seeds_ptr + req_state)
    effective_temp = temperature if SAMPLE_PROBABILISTIC else 0.0
    prev_token = tl.load(anchor_ptr + row * anchor_stride_req).to(tl.int64)

    for step in range(NUM_STEPS):
        flat = row * NUM_STEPS + step
        pred_id = tl.minimum(tl.maximum(prev_token, 0), max_vocab_id)
        cand_row_ptr = cand_ids_ptr + row * cand_stride_req + step * cand_stride_step
        raw_cand_ids = tl.load(cand_row_ptr + offs_k, mask=mask_k, other=0)
        cand_ids = tl.minimum(tl.maximum(raw_cand_ids.to(tl.int64), 0), max_vocab_id)
        scores = tl.load(
            unary_ptr + row * unary_stride_req + step * unary_stride_step + offs_k,
            mask=mask_k,
            other=0.0,
        ).to(tl.float32)

        hidden_row_ptr = hidden_ptr + row * hidden_stride_req + step * hidden_stride_step
        pred_row_ptr = pred_table_ptr + pred_id * pred_stride_vocab
        for r0 in range(0, rank, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            mask_r = offs_r < rank
            pred_vec = tl.load(pred_row_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            hidden_vec = tl.load(hidden_row_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            pred_hidden = pred_vec * hidden_vec
            succ_tile = tl.load(
                succ_table_ptr + cand_ids[:, None] * succ_stride_vocab + offs_r[None, :],
                mask=mask_k[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            scores += tl.sum(succ_tile * pred_hidden[None, :], axis=1)

        if effective_temp == 0.0:
            # torch.argmax picks the first NaN even when another candidate is +inf.
            is_nan = scores != scores
            choice_scores = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), scores)
        else:
            position = tl.load(sample_pos_ptr + flat) - 1 + _DRAFT_NOISE_SALT
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, raw_cand_ids.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(tl.where(mask_k, choice_scores, -float("inf")), axis=0, return_indices=True)
        index = tl.minimum(index, TOP_K - 1)
        tl.store(
            realized_scores_ptr + row * scores_stride_req + step * scores_stride_step + offs_k,
            scores,
            mask=mask_k,
        )
        token = tl.load(cand_row_ptr + index)
        tl.store(tokens_ptr + row * tokens_stride_req + step * tokens_stride_step, token)
        prev_token = token.to(tl.int64)


def dflash2_fused_score_walk(
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    projected_hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    sample_pos: torch.Tensor,
    req_state_idx: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    draft_tokens: torch.Tensor,
    realized_scores: torch.Tensor,
    *,
    sample_probabilistic: bool,
    use_fp64: bool = False,
) -> torch.Tensor:
    """Score only the realized predecessor at each DFlash2 step and sample the walk.

    Returns the unit-inner-stride ``candidate_ids`` view/copy so probabilistic
    callers can pass it straight to ``CandidateSampler._cache_draft_logits``.
    """
    if candidate_ids.ndim != 3:
        raise ValueError(f"Expected 3D candidate_ids [B, L, K], got shape {tuple(candidate_ids.shape)}.")
    num_reqs, num_steps, top_k = candidate_ids.shape
    if predecessor_codebook.ndim != 2 or successor_codebook.shape != predecessor_codebook.shape:
        raise ValueError(
            "Expected matching 2D predecessor/successor codebooks [V, R], "
            f"got {tuple(predecessor_codebook.shape)} and {tuple(successor_codebook.shape)}."
        )
    vocab_size, rank = predecessor_codebook.shape
    if vocab_size <= 0 or rank <= 0 or num_steps <= 0 or top_k <= 0:
        raise ValueError(
            f"Expected positive (vocab_size, rank, num_steps, top_k), got {(vocab_size, rank, num_steps, top_k)}."
        )
    if unary_logits.shape != candidate_ids.shape or projected_hidden.shape != (num_reqs, num_steps, rank):
        raise ValueError(
            f"Inconsistent DFlash2 selector inputs: unary_logits={tuple(unary_logits.shape)}, "
            f"projected_hidden={tuple(projected_hidden.shape)}, expected {(num_reqs, num_steps, top_k)} "
            f"and {(num_reqs, num_steps, rank)}."
        )
    if anchor_token_ids.shape != (num_reqs,):
        raise ValueError(f"Expected 1D anchor_token_ids [{num_reqs}], got {tuple(anchor_token_ids.shape)}.")
    if num_reqs == 0:
        return candidate_ids

    if predecessor_codebook.stride(-1) != 1:
        predecessor_codebook = predecessor_codebook.contiguous()
    if successor_codebook.stride(-1) != 1:
        successor_codebook = successor_codebook.contiguous()
    if candidate_ids.stride(-1) != 1:
        candidate_ids = candidate_ids.contiguous()
    if unary_logits.stride(-1) != 1:
        unary_logits = unary_logits.contiguous()
    if projected_hidden.stride(-1) != 1:
        projected_hidden = projected_hidden.contiguous()
    sample_pos = sample_pos.contiguous()
    req_state_idx = req_state_idx.contiguous()
    temperature = temperature.contiguous()
    seeds = seeds.contiguous()
    if realized_scores.stride(-1) != 1:
        raise ValueError("realized_scores must have unit inner stride.")

    block_k = triton.next_power_of_2(top_k)
    block_r = min(_RANK_TILE, max(16, triton.next_power_of_2(rank)))
    _dflash2_fused_score_walk_kernel[(num_reqs,)](
        predecessor_codebook,
        successor_codebook,
        candidate_ids,
        unary_logits,
        projected_hidden,
        anchor_token_ids,
        sample_pos,
        req_state_idx,
        temperature,
        seeds,
        draft_tokens,
        realized_scores,
        predecessor_codebook.stride(0),
        successor_codebook.stride(0),
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        unary_logits.stride(0),
        unary_logits.stride(1),
        projected_hidden.stride(0),
        projected_hidden.stride(1),
        anchor_token_ids.stride(0),
        draft_tokens.stride(0),
        draft_tokens.stride(1),
        realized_scores.stride(0),
        realized_scores.stride(1),
        rank,
        vocab_size,
        NUM_STEPS=num_steps,
        TOP_K=top_k,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        SAMPLE_PROBABILISTIC=sample_probabilistic,
        USE_FP64=use_fp64,
    )
    return candidate_ids
