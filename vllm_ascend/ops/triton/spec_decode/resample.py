# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Categorical resampling for speculative decoding on Ascend NPU."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton
from vllm_ascend.utils import vllm_version_is

_RESAMPLE_BLOCK_SIZE = 1024


def _get_vectorcore_num() -> int:
    try:
        return int(get_vectorcore_num())
    except AssertionError:
        init_device_properties_triton()
        return int(get_vectorcore_num())


@triton.jit
def _one_hot_rejected_token(token, vocab_size):
    # Check the original width first. Narrowing 2**32 + k would exclude token k.
    # Keep the vector comparison in int32 to avoid scalarization on Ascend.
    return tl.where((token >= 0) & (token < vocab_size), token, -1).to(tl.int32)


@triton.jit(
    do_not_specialize=["num_reqs"],
    do_not_specialize_on_alignment=[
        "target_rejected_logsumexp_ptr",
        "draft_rejected_logsumexp_ptr",
        "rejected_step_ptr",
        "cu_num_logits_ptr",
        "expanded_idx_mapping_ptr",
        "draft_sampled_ptr",
        "temp_ptr",
        "draft_temp_ptr",
    ],
)
def _resample_kernel(
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    local_mass_ptr,
    local_mass_stride,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_logsumexp_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_rejected_logsumexp_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    draft_temp_ptr,
    cumulative_log_p_ptr,
    num_reqs,
    num_blocks,
    vocab_size,
    draft_vocab_size,
    BLOCK_SIZE: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    NAN_SAFE: tl.constexpr,
):
    """Compute one probability-mass statistic per request/vocabulary block."""
    worker_id = tl.program_id(0)
    num_workers = tl.num_programs(0)
    total_tasks = num_reqs * num_blocks
    tasks_per_worker = total_tasks // num_workers
    extra_tasks = total_tasks % num_workers
    task_start = worker_id * tasks_per_worker + tl.minimum(worker_id, extra_tasks)
    task_count = tasks_per_worker + (worker_id < extra_tasks)
    if task_count <= 0:
        return
    task_end = task_start + task_count
    first_req = task_start // num_blocks
    last_req = (task_end - 1) // num_blocks
    block_lanes = tl.arange(0, BLOCK_SIZE)

    for req_idx in tl.range(first_req, last_req + 1):
        resample_idx = tl.load(rejected_step_ptr + req_idx)
        # Cast to int64 before pointer arithmetic: triton-ascend computes
        # offsets in int32, which overflows when num_logits exceeds INT32_MAX
        # (upstream vllm #46560).
        start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
        end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
        resample_token_idx = start_idx + resample_idx
        req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)
        temperature = tl.load(temp_ptr + req_state_idx).to(tl.float32)
        is_greedy = temperature == 0.0
        is_bonus = resample_token_idx == end_idx - 1
        needs_resample = (~is_greedy) | is_bonus

        if needs_resample:
            req_task_base = req_idx * num_blocks
            b_start = tl.maximum(task_start - req_task_base, 0)
            b_end = tl.minimum(task_end - req_task_base, num_blocks)
            rejected_draft_token_i64 = tl.load(draft_sampled_ptr + resample_token_idx + 1, mask=not is_bonus, other=0)
            is_valid_rejected_draft = rejected_draft_token_i64 >= 0
            rejected_draft_token = _one_hot_rejected_token(rejected_draft_token_i64, vocab_size)
            target_row_ptr = target_logits_ptr + resample_token_idx * target_logits_stride

            if is_bonus or not is_valid_rejected_draft:
                argmax_row_ptr = local_argmax_ptr + req_idx * local_argmax_stride
                max_row_ptr = local_max_ptr + req_idx * local_max_stride
                mass_row_ptr = local_mass_ptr + req_idx * local_mass_stride
                for block_idx in tl.range(b_start, b_end):
                    vocab_offsets = block_idx * BLOCK_SIZE + block_lanes
                    vocab_mask = vocab_offsets < vocab_size
                    target_block_logits = tl.load(
                        target_row_ptr + vocab_offsets,
                        mask=vocab_mask,
                        other=float("-inf"),
                    ).to(tl.float32)
                    block_max, block_argmax = tl.max(target_block_logits, axis=0, return_indices=True)
                    tl.store(argmax_row_ptr + block_idx, block_idx * BLOCK_SIZE + block_argmax)
                    tl.store(max_row_ptr + block_idx, block_max)
                    if not is_greedy:
                        has_mass = block_max > float("-inf")
                        safe_block_max = tl.where(has_mass, block_max, 0.0)
                        block_sumexp = tl.where(
                            has_mass, tl.sum(tl.exp(target_block_logits - safe_block_max), axis=0), 0.0
                        )
                        tl.store(mass_row_ptr + block_idx, block_sumexp)
            else:
                target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx).to(tl.float32)
                if USE_BLOCK_VERIFICATION and HAS_DRAFT_LOGITS:
                    # block residual: max(p_tau * M_b - M_s, 0).
                    log_p_tau = tl.load(cumulative_log_p_ptr + resample_token_idx - 1, mask=resample_idx > 0, other=0.0)
                if HAS_DRAFT_LOGITS:
                    draft_temperature = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
                    safe_draft_temp = tl.where(draft_temperature != 0.0, draft_temperature, 1.0)
                    draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx).to(tl.float32)
                    draft_row_ptr = (
                        draft_logits_ptr + req_state_idx * draft_logits_stride_0 + resample_idx * draft_logits_stride_1
                    )
                mass_row_ptr = local_mass_ptr + req_idx * local_mass_stride
                for block_idx in tl.range(b_start, b_end):
                    vocab_offsets = block_idx * BLOCK_SIZE + block_lanes
                    vocab_mask = vocab_offsets < vocab_size
                    target_block_logits = tl.load(
                        target_row_ptr + vocab_offsets,
                        mask=vocab_mask,
                        other=float("-inf"),
                    ).to(tl.float32)
                    target_log_probs_base = target_block_logits - target_lse
                    target_log_probs = target_log_probs_base
                    if USE_BLOCK_VERIFICATION and HAS_DRAFT_LOGITS:
                        target_log_probs += log_p_tau
                    target_prob = tl.exp(target_log_probs)

                    if HAS_DRAFT_LOGITS:
                        draft_block_logits = tl.load(
                            draft_row_ptr + vocab_offsets,
                            mask=vocab_mask & (vocab_offsets < draft_vocab_size),
                            other=float("-inf"),
                        ).to(tl.float32)
                        draft_block_logits = draft_block_logits / safe_draft_temp
                        draft_prob = tl.exp(draft_block_logits - draft_lse)
                        # NPU: upstream #46665 computes this residual in log space
                        # with tldevice.log1p(-ratio); that extern is unavailable
                        # on triton-ascend, and this kernel works in mass space.
                        # The subtraction is still exact where it matters: by the
                        # Sterbenz lemma, target_prob - draft_prob is exactly
                        # representable in fp32 when the two probabilities are
                        # within a factor of 2, so no catastrophic cancellation
                        # occurs when the draft closely matches the target.
                        token_mass = tl.maximum(target_prob - draft_prob, 0.0)
                        if NAN_SAFE:
                            token_mass = tl.where(
                                draft_lse != draft_lse,
                                tl.exp(target_log_probs_base),
                                token_mass,
                            )
                    else:
                        token_mass = tl.where(vocab_offsets != rejected_draft_token, target_prob, 0.0)

                    token_mass = tl.where(vocab_mask, token_mass, 0.0)
                    tl.store(mass_row_ptr + block_idx, tl.sum(token_mass, axis=0))


@triton.jit(
    do_not_specialize_on_alignment=[
        "num_sampled_ptr",
        "target_rejected_logsumexp_ptr",
        "draft_rejected_logsumexp_ptr",
        "rejected_step_ptr",
        "cu_num_logits_ptr",
        "expanded_idx_mapping_ptr",
        "draft_sampled_ptr",
        "temp_ptr",
        "draft_temp_ptr",
        "seed_ptr",
        "pos_ptr",
    ],
)
def _categorical_finalize_kernel(
    sampled_ptr,
    sampled_stride,
    num_sampled_ptr,
    local_argmax_ptr,
    local_argmax_stride,
    local_max_ptr,
    local_max_stride,
    local_mass_ptr,
    local_mass_stride,
    target_logits_ptr,
    target_logits_stride,
    target_rejected_logsumexp_ptr,
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_rejected_logsumexp_ptr,
    rejected_step_ptr,
    cu_num_logits_ptr,
    expanded_idx_mapping_ptr,
    draft_sampled_ptr,
    temp_ptr,
    draft_temp_ptr,
    seed_ptr,
    pos_ptr,
    cumulative_log_p_ptr,
    vocab_size,
    draft_vocab_size,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
    PADDED_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    RESAMPLE_NOISE_SALT: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    NAN_SAFE: tl.constexpr,
):
    """Select the final token using one global categorical threshold per request."""
    req_idx = tl.program_id(0)
    resample_idx = tl.load(rejected_step_ptr + req_idx)
    # Cast to int64 before pointer arithmetic: triton-ascend computes
    # offsets in int32, which overflows when num_logits exceeds INT32_MAX
    # (upstream vllm #46560).
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    resample_token_idx = start_idx + resample_idx
    req_state_idx = tl.load(expanded_idx_mapping_ptr + resample_token_idx).to(tl.int64)

    temperature = tl.load(temp_ptr + req_state_idx).to(tl.float32)
    is_greedy = temperature == 0.0
    is_bonus = resample_token_idx == end_idx - 1

    block_ids = tl.arange(0, PADDED_NUM_BLOCKS)
    valid_block_mask = block_ids < num_blocks

    # Early exit for greedy requests: avoid RNG, cumsum, and target logit reloads.
    if is_greedy:
        if is_bonus:
            greedy_block_max = tl.load(
                local_max_ptr + req_idx * local_max_stride + block_ids,
                mask=valid_block_mask,
                other=float("-inf"),
            ).to(tl.float32)
            greedy_block_max = tl.where(greedy_block_max != greedy_block_max, float("-inf"), greedy_block_max)
            greedy_selected_block = tl.argmax(greedy_block_max, axis=0)
            greedy_sampled_token = tl.load(local_argmax_ptr + req_idx * local_argmax_stride + greedy_selected_block)
            tl.store(sampled_ptr + req_idx * sampled_stride + resample_idx, greedy_sampled_token)
        # Greedy rejection already wrote the target argmax in the verification kernel.
        tl.store(num_sampled_ptr + req_idx, resample_idx + 1)
        return

    rejected_draft_token_i64 = tl.load(draft_sampled_ptr + resample_token_idx + 1, mask=not is_bonus, other=0)
    is_valid_rejected_draft = rejected_draft_token_i64 >= 0
    rejected_draft_token = _one_hot_rejected_token(rejected_draft_token_i64, vocab_size)
    is_random_bonus = is_bonus | (~is_valid_rejected_draft)
    is_random_residual = (~is_bonus) & is_valid_rejected_draft

    # One random value defines one point on the whole vocabulary-mass interval.
    seed = tl.load(seed_ptr + req_state_idx)
    position = tl.load(pos_ptr + resample_token_idx).to(tl.int32)
    # Rejection conditions its draw; residual sampling needs a separate RNG domain.
    position += tl.where(is_random_residual, RESAMPLE_NOISE_SALT, 0)
    uniform = tl.max(tl.rand(tl.randint(seed, position), tl.arange(0, 1)).to(tl.float32), axis=0)

    stored_block_mass = tl.load(
        local_mass_ptr + req_idx * local_mass_stride + block_ids,
        mask=valid_block_mask,
        other=0.0,
    ).to(tl.float32)

    # Target-distribution blocks use local maxima; convert masses to a common scale.
    if is_random_bonus:
        bonus_block_max = tl.load(
            local_max_ptr + req_idx * local_max_stride + block_ids,
            mask=valid_block_mask,
            other=float("-inf"),
        ).to(tl.float32)
        bonus_global_max = tl.max(bonus_block_max, axis=0)
        safe_bonus_global_max = tl.where(bonus_global_max > float("-inf"), bonus_global_max, 0.0)
        block_mass = stored_block_mass * tl.exp(bonus_block_max - safe_bonus_global_max)
    else:
        safe_bonus_global_max = tl.full((), 0.0, tl.float32)
        block_mass = stored_block_mass
    block_mass = tl.where(valid_block_mask, block_mass, 0.0)

    total_mass = tl.sum(block_mass, axis=0)
    has_total_mass = total_mass > 0.0
    global_threshold = uniform * total_mass
    block_prefix = tl.cumsum(block_mass, axis=0)
    candidate_blocks = tl.where(
        (block_prefix > global_threshold) & valid_block_mask & has_total_mass,
        block_ids,
        PADDED_NUM_BLOCKS,
    )
    min_cand_block = tl.min(candidate_blocks, axis=0)
    fallback_block = tl.max(
        tl.where(valid_block_mask & (block_mass > 0.0), block_ids, 0),
        axis=0,
    )
    selected_block = tl.where(min_cand_block < PADDED_NUM_BLOCKS, min_cand_block, fallback_block)
    block_prefix_before = tl.sum(tl.where(valid_block_mask & (block_ids < selected_block), block_mass, 0.0), axis=0)
    remaining_threshold = tl.maximum(global_threshold - block_prefix_before, 0.0)

    # Rebuild token masses only for the selected block.
    block_offsets = tl.arange(0, BLOCK_SIZE)
    token_ids = selected_block * BLOCK_SIZE + block_offsets
    valid_token_mask = token_ids < vocab_size
    active_token_mask = valid_token_mask & has_total_mass
    target_block_logits = tl.load(
        target_logits_ptr + resample_token_idx * target_logits_stride + token_ids,
        mask=active_token_mask,
        other=float("-inf"),
    ).to(tl.float32)

    if is_random_bonus:
        selected_block_max = tl.load(
            local_max_ptr + req_idx * local_max_stride + selected_block,
            mask=has_total_mass,
            other=0.0,
        ).to(tl.float32)
        safe_bonus_logits = tl.where(active_token_mask, target_block_logits, float("-inf"))
        selected_block_scale = tl.exp(selected_block_max - safe_bonus_global_max)
        token_mass = tl.exp(safe_bonus_logits - selected_block_max) * selected_block_scale
    else:
        target_lse = tl.load(target_rejected_logsumexp_ptr + req_idx, mask=has_total_mass, other=0.0).to(tl.float32)
        residual_target_logits = tl.where(active_token_mask, target_block_logits, float("-inf"))
        target_log_probs_base = residual_target_logits - target_lse
        target_log_probs = target_log_probs_base
        if USE_BLOCK_VERIFICATION and HAS_DRAFT_LOGITS:
            log_p_tau = tl.load(
                cumulative_log_p_ptr + resample_token_idx - 1,
                mask=has_total_mass & (resample_idx > 0),
                other=0.0,
            )
            target_log_probs += log_p_tau
        target_prob = tl.exp(target_log_probs)

        if HAS_DRAFT_LOGITS:
            draft_block_logits = tl.load(
                draft_logits_ptr
                + req_state_idx * draft_logits_stride_0
                + resample_idx * draft_logits_stride_1
                + token_ids,
                mask=active_token_mask & (token_ids < draft_vocab_size),
                other=float("-inf"),
            ).to(tl.float32)
            draft_temperature = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
            draft_block_logits = draft_block_logits / tl.where(draft_temperature != 0.0, draft_temperature, 1.0)
            draft_lse = tl.load(draft_rejected_logsumexp_ptr + req_idx, mask=has_total_mass, other=0.0).to(tl.float32)
            draft_prob = tl.exp(draft_block_logits - draft_lse)
            token_mass = tl.maximum(target_prob - draft_prob, 0.0)
            if NAN_SAFE:
                token_mass = tl.where(
                    draft_lse != draft_lse,
                    tl.exp(target_log_probs_base),
                    token_mass,
                )
        else:
            token_mass = tl.where(token_ids != rejected_draft_token, target_prob, 0.0)

    token_mass = tl.where(active_token_mask, token_mass, 0.0)
    selected_block_mass = tl.sum(token_mass, axis=0)
    has_selected_block_mass = selected_block_mass > 0.0
    token_prefix = tl.cumsum(token_mass, axis=0)
    candidate_offsets = tl.where(
        (token_prefix > remaining_threshold) & valid_token_mask & has_selected_block_mass,
        block_offsets,
        BLOCK_SIZE,
    )
    selected_offset = tl.min(candidate_offsets, axis=0)
    fallback_offset = tl.max(tl.where(valid_token_mask & (token_mass > 0.0), block_offsets, 0), axis=0)
    selected_offset = tl.where(selected_offset < BLOCK_SIZE, selected_offset, fallback_offset)

    categorical_token = tl.minimum(selected_block * BLOCK_SIZE + selected_offset, vocab_size - 1).to(tl.int64)
    needs_argmax_fallback = ~(has_total_mass & has_selected_block_mass)
    if needs_argmax_fallback:
        # Cold fallback when residual mass underflows to zero (e.g. a sharp
        # single-token post-top_p distribution where fp32 target_prob ==
        # draft_prob == 1.0): scan target_logits for the exact target argmax
        # instead of emitting token 0 (<bos>), keeping zero hot-path cost.
        best_max = tl.full((), float("-inf"), tl.float32)
        best_token = tl.full((), 0, tl.int64)
        for block_idx in tl.range(0, num_blocks):
            fb_offsets = block_idx * BLOCK_SIZE + block_offsets
            fb_mask = fb_offsets < vocab_size
            fb_logits = tl.load(
                target_logits_ptr + resample_token_idx * target_logits_stride + fb_offsets,
                mask=fb_mask,
                other=float("-inf"),
            ).to(tl.float32)
            fb_logits = tl.where(fb_logits != fb_logits, float("-inf"), fb_logits)
            fb_max = tl.max(fb_logits, axis=0)
            fb_argmax = tl.argmax(fb_logits, axis=0)
            fb_token = (block_idx * BLOCK_SIZE + fb_argmax).to(tl.int64)
            is_better = fb_max > best_max
            best_max = tl.where(is_better, fb_max, best_max)
            best_token = tl.where(is_better, fb_token, best_token)
        categorical_token = best_token

    tl.store(sampled_ptr + req_idx * sampled_stride + resample_idx, categorical_token)
    tl.store(num_sampled_ptr + req_idx, resample_idx + 1)


def resample(
    sampled: torch.Tensor,
    num_sampled: torch.Tensor,
    target_logits: torch.Tensor,
    target_rejected_logsumexp: torch.Tensor,
    draft_logits: torch.Tensor | None,
    draft_rejected_logsumexp: torch.Tensor,
    cu_num_logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    draft_sampled: torch.Tensor,
    temperature: torch.Tensor,
    seed: torch.Tensor,
    pos: torch.Tensor,
    has_draft_logits: bool | None = None,
    cumulative_log_p: torch.Tensor | None = None,
    use_block_verification: bool = False,
    draft_temperature: torch.Tensor | None = None,
) -> None:
    """Resample the first rejected token or the bonus token in place.

    ``sampled`` and ``num_sampled`` use the same names and ownership as the
    surrounding ``rejection_sample`` path. Random rejection/bonus tokens are
    written to ``sampled[req_idx, num_sampled[req_idx]]`` and ``num_sampled`` is
    advanced by one. Greedy non-bonus rows preserve the target argmax already
    written by the verification kernel and only advance ``num_sampled``.

    ``draft_logits`` contains raw cached logits; draft logsumexp statistics
    must include temperature scaling, as in the verification path.

    ``target_logits`` and full ``draft_logits`` support fp16, bf16, and fp32;
    probability-mass arithmetic is fp32. Their vocabulary dimension must be
    contiguous. ``draft_logits=None`` selects the one-hot draft path. Callers
    that already replaced ``None`` with a dummy tensor can pass
    ``has_draft_logits=False`` explicitly to preserve the same semantics.

    Block verification scales full-draft residuals by the accepted prefix's
    joint ratio from ``cumulative_log_p``. For one-hot drafts that factor
    cancels under normalization, as in upstream.
    """
    if draft_temperature is None:
        draft_temperature = temperature
    if use_block_verification:
        assert cumulative_log_p is not None
    num_reqs = cu_num_logits.shape[0] - 1
    if num_reqs == 0:
        return

    vocab_size = target_logits.shape[1]
    draft_vocab_size = vocab_size
    if vocab_size == 0:
        raise ValueError("vocab_size must be greater than 0")
    if target_logits.stride(-1) != 1:
        raise ValueError("target_logits vocabulary dimension must be contiguous")

    if has_draft_logits is None:
        has_draft_logits = draft_logits is not None
    if has_draft_logits:
        if draft_logits is None:
            raise ValueError("draft_logits cannot be None when has_draft_logits=True")
        if draft_logits.stride(-1) != 1:
            raise ValueError("draft_logits vocabulary dimension must be contiguous")
        draft_vocab_size = draft_logits.size(-1)
        if vllm_version_is("0.35.0"):
            vocab_size = min(vocab_size, draft_vocab_size)
        else:
            # Main treats target-only tokens as having zero draft mass.
            assert draft_vocab_size <= vocab_size
    elif draft_logits is None:
        draft_logits = target_logits.new_empty(1, 1, 1)

    num_blocks = triton.cdiv(vocab_size, _RESAMPLE_BLOCK_SIZE)
    local_argmax = torch.empty((num_reqs, num_blocks), dtype=torch.int64, device=target_logits.device)
    local_max = torch.empty((num_reqs, num_blocks), dtype=torch.float32, device=target_logits.device)
    local_mass = torch.empty((num_reqs, num_blocks), dtype=torch.float32, device=target_logits.device)
    num_workers = min(_get_vectorcore_num(), num_reqs * num_blocks)

    _resample_kernel[(num_workers,)](
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        local_mass,
        local_mass.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        draft_temperature,
        cumulative_log_p,
        num_reqs,
        num_blocks,
        vocab_size,
        draft_vocab_size,
        BLOCK_SIZE=_RESAMPLE_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        USE_BLOCK_VERIFICATION=use_block_verification,
        NAN_SAFE=not vllm_version_is("0.35.0"),
        has_auto_blockify_blacklist_op=True,
    )

    _categorical_finalize_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        local_argmax,
        local_argmax.stride(0),
        local_max,
        local_max.stride(0),
        local_mass,
        local_mass.stride(0),
        target_logits,
        target_logits.stride(0),
        target_rejected_logsumexp,
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        draft_rejected_logsumexp,
        num_sampled,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        draft_temperature,
        seed,
        pos,
        cumulative_log_p,
        vocab_size,
        draft_vocab_size,
        num_blocks,
        BLOCK_SIZE=_RESAMPLE_BLOCK_SIZE,
        PADDED_NUM_BLOCKS=triton.next_power_of_2(num_blocks),
        HAS_DRAFT_LOGITS=has_draft_logits,
        RESAMPLE_NOISE_SALT=1 << 29,
        USE_BLOCK_VERIFICATION=use_block_verification,
        NAN_SAFE=not vllm_version_is("0.35.0"),
    )
