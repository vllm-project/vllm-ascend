# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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


import functools
import inspect
from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _TL_RAND_MIN, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_cumulative_log_p_kernel,
    _compute_global_residual_mass,
    _compute_local_residual_mass_kernel,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_global_logsumexp as _compute_global_lse,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
    _compute_local_logits_stats_kernel as _compute_block_stats_kernel,
)

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ops.triton.spec_decode.entropy_verify import (
    _compute_entropy_threshold,
    _entropy_partials_kernel,
    _entropy_verify,
)
from vllm_ascend.ops.triton.spec_decode.resample import resample
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

_ENTROPY_EPSILON = 1e-10


def _validate_draft_logits_row_mapping(
    row_mapping: torch.Tensor,
    *,
    device: torch.device,
    expected_num_slots: int,
) -> None:
    """Validate sharded draft-logits row mapping before any kernel launch."""
    if row_mapping.ndim != 1:
        raise ValueError(f"draft_logits_row_mapping must be 1D, got shape {tuple(row_mapping.shape)}.")
    if row_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"draft_logits_row_mapping must be int32 or int64, got {row_mapping.dtype}.")
    if row_mapping.device != device:
        raise ValueError("draft_logits_row_mapping must be on the same device as target_logits.")
    if not row_mapping.is_contiguous():
        raise ValueError("draft_logits_row_mapping must be contiguous.")
    if row_mapping.shape[0] < expected_num_slots:
        raise ValueError(
            f"draft_logits_row_mapping length ({row_mapping.shape[0]}) must cover request slots ({expected_num_slots})."
        )


@functools.lru_cache(maxsize=8)
def _class_stale_drafts_arity(cache_cls: type) -> int | None:
    stale_fn = getattr(cache_cls, "stale_drafts", None)
    if not callable(stale_fn):
        return None
    params = list(inspect.signature(stale_fn).parameters.values())
    if params and params[0].name == "self":
        params = params[1:]
    positional = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional)


def _stale_drafts_arity(draft_logits_cache: object) -> int:
    arity = _class_stale_drafts_arity(type(draft_logits_cache))
    if arity is not None:
        return arity
    stale_fn = getattr(draft_logits_cache, "stale_drafts", None)
    if not callable(stale_fn):
        return 0
    params = list(inspect.signature(stale_fn).parameters.values())
    positional = [
        p for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if positional:
        return len(positional)
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return 1
    return 0


def _prepare_verify_draft_sampled(
    draft_logits_cache: "torch.Tensor | DraftLogitsCache | None",
    draft_sampled: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    *,
    target_vocab_size: int,
    target_device: torch.device,
    expected_num_slots: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Resolve draft_logits_cache and build a non-in-place verification copy of draft_sampled.

    Supports all three caller shapes (None, raw Tensor, DraftLogitsCache):
    - None: pass through untouched.
    - Raw Tensor: no row mapping or stale_drafts check; still mask draft tokens
      outside a physically narrower draft vocabulary to -1.
    - DraftLogitsCache: validate row_mapping before any kernel launch, enforce
      stale_drafts ownership checking when sharded (compatible with both pre- and
      post-vllm#70479 signatures), and mask out-of-draft-vocab draft tokens to -1.
    """
    if draft_logits_cache is None:
        return None, None, draft_sampled

    if isinstance(draft_logits_cache, torch.Tensor):
        draft_logits = draft_logits_cache
        verify_drafts = draft_sampled
        if draft_logits.size(-1) < target_vocab_size:
            oob_draft = (expanded_local_pos > 0) & (verify_drafts >= draft_logits.size(-1))
            verify_drafts = verify_drafts.masked_fill(oob_draft, -1)
        return draft_logits, None, verify_drafts

    draft_logits = draft_logits_cache.values
    draft_logits_row_mapping = draft_logits_cache.row_mapping
    verify_drafts = draft_sampled
    if draft_logits_row_mapping is not None:
        _validate_draft_logits_row_mapping(
            draft_logits_row_mapping,
            device=target_device,
            expected_num_slots=expected_num_slots,
        )
        arity = _stale_drafts_arity(draft_logits_cache)
        if arity == 0:
            raise RuntimeError("Sharded DraftLogitsCache requires stale_drafts() ownership validation.")
        # TODO: Drop the 1-arg InputBatch shim once the pinned vLLM includes
        # upstream vllm#70479 (2-arg stale_drafts(expanded_idx_mapping, expanded_local_pos)).
        if arity >= 2:
            stale = draft_logits_cache.stale_drafts(expanded_idx_mapping, expanded_local_pos)
        else:
            chunk_view = SimpleNamespace(
                expanded_idx_mapping=expanded_idx_mapping,
                expanded_local_pos=expanded_local_pos,
            )
            stale = draft_logits_cache.stale_drafts(chunk_view)
        if stale is None:
            raise RuntimeError("Sharded DraftLogitsCache.stale_drafts() unexpectedly returned None.")
        verify_drafts = verify_drafts.masked_fill(stale, -1)

    if draft_logits.size(-1) < target_vocab_size:
        # Reject contract-violating draft IDs in [draft_vocab_size, target_vocab_size)
        # up front so finite target log-probs cannot falsely pass ratio tests
        # against a -inf draft log-prob.
        oob_draft = (expanded_local_pos > 0) & (verify_drafts >= draft_logits.size(-1))
        verify_drafts = verify_drafts.masked_fill(oob_draft, -1)
    return draft_logits, draft_logits_row_mapping, verify_drafts


@triton.jit
def _probabilistic_rejection_kernel(
    # [num_reqs, num_speculative_steps + 1]
    sampled_ptr,
    sampled_stride,
    # [num_reqs]
    rejected_steps_ptr,
    # [num_reqs]
    target_rejected_logsumexp_ptr,
    # [num_reqs]
    draft_rejected_logsumexp_ptr,
    # [num_logits, V]
    target_logits_ptr,
    target_logits_stride,
    # [num_logits, num_blocks]
    target_local_argmax_ptr,
    target_local_argmax_stride,
    # [num_logits, num_blocks]
    target_local_max_ptr,
    target_local_max_stride,
    # [num_logits, num_blocks]
    target_local_sumexp_ptr,
    target_local_sumexp_stride,
    # [num_logits]
    draft_sampled_ptr,
    # [num_cache_rows, num_speculative_steps, V]
    draft_logits_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    draft_vocab_size,
    # [max_num_reqs] Request state -> local cache row; None when replicated.
    draft_logits_row_mapping_ptr,
    # [num_logits, num_blocks]
    draft_local_max_ptr,
    draft_local_max_stride,
    # [num_logits, num_blocks]
    draft_local_sumexp_ptr,
    draft_local_sumexp_stride,
    # [num_reqs + 1]
    cu_num_logits_ptr,
    # [num_reqs]
    idx_mapping_ptr,
    # [max_num_reqs]
    temp_ptr,
    draft_temp_ptr,
    # [max_num_reqs]
    seed_ptr,
    # [num_logits]
    pos_ptr,
    # [num_speculative_steps]
    synthetic_conditional_rates_ptr,
    # [num_logits]
    cumulative_log_p_ptr,
    # [num_logits, num_blocks]
    local_residual_mass_ptr,
    local_residual_mass_stride,
    # [num_logits, num_blocks], same layout as target_local_sumexp
    entropy_partials_ptr,
    vocab_num_blocks,
    PADDED_VOCAB_NUM_BLOCKS: tl.constexpr,
    HAS_DRAFT_LOGITS: tl.constexpr,
    SYNTHETIC_MODE: tl.constexpr,
    USE_BLOCK_VERIFICATION: tl.constexpr,
    USE_ENTROPY_VERIFY: tl.constexpr,
    POSTERIOR_THRESHOLD: tl.constexpr,
    POSTERIOR_ALPHA: tl.constexpr,
    NAN_SAFE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    # Cast to int64 before pointer arithmetic: triton-ascend computes
    # offsets in int32, which overflows when num_logits exceeds INT32_MAX
    # (upstream vllm #46560).
    req_state_idx = tl.load(idx_mapping_ptr + req_idx).to(tl.int64)
    draft_row = req_state_idx
    if HAS_DRAFT_LOGITS:
        draft_row = draft_logits_row(req_state_idx, draft_logits_row_mapping_ptr)
    safe_draft_row = tl.maximum(draft_row, 0)
    has_draft_row = draft_row >= 0
    start_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_tokens = end_idx - start_idx
    seed = tl.load(seed_ptr + req_state_idx)  # noqa: F841
    temp = tl.load(temp_ptr + req_state_idx).to(tl.float32)

    rejected_step = tl.full((), 0, tl.int64)
    target_lse = 0.0
    draft_lse = 0.0
    accepted = True
    for i in range(num_tokens - 1):
        if accepted:
            logit_idx = start_idx + i
            draft_sampled = tl.load(draft_sampled_ptr + logit_idx + 1)
            if temp == 0.0:
                # Greedy sampling. Accept IFF draft matches target argmax.
                # NOTE: Target argmax is stored directly so that resampling
                # can be skipped upon rejection.
                target_blocks = tl.arange(0, PADDED_VOCAB_NUM_BLOCKS)
                target_blocks_mask = target_blocks < vocab_num_blocks
                target_local_max = tl.load(
                    target_local_max_ptr + logit_idx * target_local_max_stride + target_blocks,
                    mask=target_blocks_mask,
                    other=float("-inf"),
                )
                max_target_block_idx = tl.argmax(target_local_max, axis=0)
                target_argmax = tl.load(
                    target_local_argmax_ptr + logit_idx * target_local_argmax_stride + max_target_block_idx
                )
                if SYNTHETIC_MODE:
                    # Synthetic acceptance: accept IFF u ~ U(0, 1) < rate.
                    # Upstream uses tl_rand32(seed, pos, includes_zero=False);
                    # NPU Triton lacks scalar tl.rand, so reuse the 1-element
                    # block + reduction pattern from the non-greedy path below.
                    u_pos = tl.load(pos_ptr + logit_idx).to(tl.int32)
                    u_seed = tl.randint(seed, u_pos)
                    u = tl.max(tl.rand(u_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                    u = tl.maximum(u, _TL_RAND_MIN)
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted &= u < rate
                    # -1 placeholder draft tokens can never be accepted.
                    accepted &= draft_sampled >= 0
                    # Keep the accepted draft token; store the target argmax
                    # upon rejection so resampling can be skipped.
                    token = tl.where(accepted, draft_sampled.to(tl.int64), target_argmax)
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, token)
                else:
                    accepted &= target_argmax == draft_sampled
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, target_argmax)
            elif USE_BLOCK_VERIFICATION:
                accepted = draft_sampled >= 0
                if HAS_DRAFT_LOGITS:
                    accepted &= has_draft_row
                if accepted:
                    u_pos = tl.load(pos_ptr + logit_idx).to(tl.int32)
                    # An uncommitted position can be verified again at a
                    # different step in the next block.
                    u_seed = tl.randint(spec_step_seed(seed, i), u_pos)
                    u = tl.max(tl.rand(u_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                    u = tl.maximum(u, _TL_RAND_MIN)
                    prefix_joint_ratio = tl.exp(tl.load(cumulative_log_p_ptr + logit_idx).to(tl.float32))
                    next_draft_token = tl.load(
                        draft_sampled_ptr + logit_idx + 2,
                        mask=i < num_tokens - 2,
                        other=-1,
                    ).to(tl.int64)
                    if next_draft_token >= 0:
                        residual_mass = _compute_global_residual_mass(
                            local_residual_mass_ptr,
                            local_residual_mass_stride,
                            prefix_joint_ratio,
                            target_logits_ptr,
                            target_logits_stride,
                            target_local_max_ptr,
                            target_local_max_stride,
                            target_local_sumexp_ptr,
                            target_local_sumexp_stride,
                            next_draft_token,
                            logit_idx + 1,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                            HAS_DRAFT_LOGITS,
                        )
                        denom = residual_mass + 1.0 - prefix_joint_ratio
                        if NAN_SAFE:
                            is_nan = (residual_mass != residual_mass) | (prefix_joint_ratio != prefix_joint_ratio)
                            h = tl.where(
                                is_nan,
                                0.0,
                                tl.where(denom > 0.0, residual_mass / denom, 1.0),
                            )
                        else:
                            h = tl.where(denom > 0.0, residual_mass / denom, 1.0)
                    else:
                        h = prefix_joint_ratio
                    if USE_ENTROPY_VERIFY:
                        threshold = _compute_entropy_threshold(
                            entropy_partials_ptr,
                            target_local_sumexp_stride,
                            logit_idx,
                            vocab_num_blocks,
                            PADDED_VOCAB_NUM_BLOCKS,
                            POSTERIOR_THRESHOLD,
                            POSTERIOR_ALPHA,
                        )
                        # A zero-mass prefix stays ineligible even if threshold * u underflows.
                        accept_prefix = (h > 0.0) & (threshold * u <= h)
                    else:
                        accept_prefix = u <= h
                    rejected_step = tl.where(accept_prefix, i + 1, rejected_step)
                    tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            else:
                # -1 is used for placeholder draft token ids that should be
                # rejected.
                is_valid_draft = draft_sampled >= 0
                if HAS_DRAFT_LOGITS:
                    is_valid_draft &= has_draft_row & (draft_sampled < draft_vocab_size)
                # Avoid possible OOB ptr access.
                draft_sampled = tl.maximum(0, draft_sampled)
                target_logit = tl.load(target_logits_ptr + logit_idx * target_logits_stride + draft_sampled).to(
                    tl.float32
                )
                target_lse = _compute_global_lse(
                    target_local_max_ptr,
                    target_local_max_stride,
                    target_local_sumexp_ptr,
                    target_local_sumexp_stride,
                    logit_idx,
                    vocab_num_blocks,
                    PADDED_VOCAB_NUM_BLOCKS,
                )
                target_log_prob = target_logit - target_lse
                # Draw the acceptance threshold u ~ U(0, 1). Upstream uses
                # tl_rand64/tl_rand32; NPU Triton lacks float64 tl_rand64 and
                # scalar tl.rand, so generate u from a 1-element block and
                # clamp away from 0 so that tl.log(u) stays finite.
                # NPU: cast pos to int32 so philox uses the 32-bit path.
                # uint64 umulhi is not supported by the Ascend vector core.
                # Position values fit in int32 in practice.
                u_pos = tl.load(pos_ptr + logit_idx).to(tl.int32)
                u_seed = tl.randint(seed, u_pos)
                u = tl.max(tl.rand(u_seed, tl.arange(0, 1)).to(tl.float32), axis=0)
                u = tl.maximum(u, _TL_RAND_MIN)
                if HAS_DRAFT_LOGITS:
                    draft_logit = tl.load(
                        draft_logits_ptr
                        + safe_draft_row * draft_logits_stride_0
                        + i * draft_logits_stride_1
                        + draft_sampled,
                        mask=is_valid_draft,
                        other=float("-inf"),
                    ).to(tl.float32)
                    # Match the temperature-scaled block statistics.
                    draft_temp = tl.load(draft_temp_ptr + req_state_idx).to(tl.float32)
                    draft_logit = draft_logit / draft_temp
                    draft_lse = _compute_global_lse(
                        draft_local_max_ptr,
                        draft_local_max_stride,
                        draft_local_sumexp_ptr,
                        draft_local_sumexp_stride,
                        logit_idx,
                        vocab_num_blocks,
                        PADDED_VOCAB_NUM_BLOCKS,
                    )
                    draft_log_prob = draft_logit - draft_lse
                else:
                    # One-hot draft: q(draft_token) = 1, log_q = 0.
                    draft_log_prob = 0.0
                if SYNTHETIC_MODE:
                    # Synthetic acceptance: accept IFF u ~ U(0, 1) < rate.
                    # The logprob/LSE values above are still needed to
                    # resample the rejected token.
                    rate = tl.load(synthetic_conditional_rates_ptr + i)
                    accepted &= u < rate
                elif USE_ENTROPY_VERIFY:
                    accepted &= _entropy_verify(
                        entropy_partials_ptr,
                        target_local_sumexp_stride,
                        logit_idx,
                        vocab_num_blocks,
                        target_log_prob,
                        draft_log_prob,
                        u,
                        PADDED_VOCAB_NUM_BLOCKS,
                        POSTERIOR_THRESHOLD,
                        POSTERIOR_ALPHA,
                    )
                else:
                    # Probability ratio test: p(x) > u * q(x)
                    # Equivalent log form: log_p(x) > log(u) + log_q(x)
                    accepted &= target_log_prob > tl.log(u) + draft_log_prob
                # -1 placeholder draft tokens can never be accepted.
                accepted &= is_valid_draft
                tl.store(sampled_ptr + req_idx * sampled_stride + i, draft_sampled)
            if not USE_BLOCK_VERIFICATION or temp == 0.0:
                rejected_step += accepted
    tl.store(rejected_steps_ptr + req_idx, rejected_step)
    if USE_BLOCK_VERIFICATION and (temp != 0.0 and rejected_step < num_tokens - 1):
        rejected_idx = start_idx + rejected_step
        target_lse = _compute_global_lse(
            target_local_max_ptr,
            target_local_max_stride,
            target_local_sumexp_ptr,
            target_local_sumexp_stride,
            rejected_idx,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS,
        )
        if HAS_DRAFT_LOGITS:
            draft_lse = _compute_global_lse(
                draft_local_max_ptr,
                draft_local_max_stride,
                draft_local_sumexp_ptr,
                draft_local_sumexp_stride,
                rejected_idx,
                vocab_num_blocks,
                PADDED_VOCAB_NUM_BLOCKS,
            )
    tl.store(target_rejected_logsumexp_ptr + req_idx, target_lse)
    tl.store(draft_rejected_logsumexp_ptr + req_idx, draft_lse)


def rejection_sample(
    # [num_logits, V]
    target_logits: torch.Tensor,
    # [max_num_reqs, num_speculative_steps, V] raw tensor, or the
    # upstream DraftLogitsCache object.
    draft_logits_cache: "torch.Tensor | DraftLogitsCache | None",
    # [num_logits]
    draft_sampled: torch.Tensor,
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor,
    # [num_logits]
    pos: torch.Tensor,
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_idx_mapping: torch.Tensor,
    # [num_logits]
    expanded_local_pos: torch.Tensor,
    # [max_num_reqs]
    temperature: torch.Tensor,
    # [max_num_reqs]
    seed: torch.Tensor,
    num_speculative_steps: int,
    # [num_speculative_steps]
    synthetic_conditional_rates: torch.Tensor | None = None,
    use_fp64: bool = False,
    use_block_verification: bool = False,
    # vLLM main (#59554) forwards these watermarking kwargs when a watermark
    # key is configured; the NPU kernels do not implement watermarking.
    contexts: torch.Tensor | None = None,
    watermarking: torch.Tensor | None = None,
    watermarking_skip_mask: torch.Tensor | None = None,
    watermark_key: int | None = None,
    # vLLM main (#53987) added FLy, an ROCm-only entropy-gated verification
    # mode. Accept the kwargs so the shared call site keeps working, but reject
    # the mode itself.
    fly_window_size: int = 0,
    fly_entropy_threshold: float = 0.3,
    fly_entropy_top_k: int = 3,
    # vLLM #65100 hints that masked vocab blocks may be skipped. The NPU
    # resampler keeps its full residual scan, which preserves the same result.
    skip_masked_vocab_blocks: bool = False,
    draft_temperature: torch.Tensor | None = None,
    # NPU-only entropy-verify knobs (#19460), kept in the tail so a
    # keyword-only ``[grid]`` relaunch would still bind every upstream
    # argument to its positional slot; plain calls bind by name and do
    # not care about position.
    use_entropy_verify: bool | None = None,
    posterior_threshold: float = 0.95,
    posterior_alpha: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Upstream passes logits after applying sampling parameters. Resolve the
    # worker configuration here to keep its sampler and chunking flow unchanged.
    # An explicit flag bypasses configuration lookup for standalone callers.
    if draft_temperature is None:
        draft_temperature = temperature
    assert draft_temperature.shape == temperature.shape
    if use_fp64:
        raise NotImplementedError("FP64 rejection sampling is not supported on NPU.")
    # Resolve None / raw Tensor / DraftLogitsCache, validate any sharded row
    # mapping before launching the stats kernels, and rebind draft_sampled to a
    # non-in-place masked copy so all four downstream calls (cumulative_log_p,
    # residual_mass, rejection, and resample) observe identical stale/OOB masks.
    draft_logits, draft_logits_row_mapping, draft_sampled = _prepare_verify_draft_sampled(
        draft_logits_cache,
        draft_sampled,
        expanded_idx_mapping,
        expanded_local_pos,
        target_vocab_size=target_logits.shape[1],
        target_device=target_logits.device,
        expected_num_slots=temperature.shape[0],
    )
    if fly_window_size > 0:
        raise NotImplementedError("FLy rejection sampling is not supported on NPU.")
    if (
        contexts is not None
        or watermarking is not None
        or watermarking_skip_mask is not None
        or watermark_key is not None
    ):
        raise NotImplementedError("Watermarking is not supported in the NPU rejection sampler.")
    if use_block_verification:
        assert synthetic_conditional_rates is None, (
            "Block verification is incompatible with synthetic acceptance rates."
        )

    if use_entropy_verify is None:
        config = get_ascend_config().rejection_sampler_config
        use_entropy_verify = config.enable_entropy_verify
        posterior_threshold = config.posterior_threshold
        posterior_alpha = config.posterior_alpha
    use_entropy_verify = use_entropy_verify and synthetic_conditional_rates is None
    if use_entropy_verify and (not (0 < posterior_threshold <= 1) or not (posterior_alpha >= 0)):
        raise ValueError("posterior_threshold must be in (0, 1] and posterior_alpha must be >= 0.")

    num_reqs = cu_num_logits.shape[0] - 1
    num_logits, vocab_size = target_logits.shape
    has_draft_logits = draft_logits is not None
    draft_vocab_size = vocab_size

    # Both upstream kernels detect bonus rows using the total logit count.
    stats_num_logits = num_logits

    if draft_logits is None:
        # When draft_logits is None, create a dummy tensor so that Triton
        # kernel signatures receive valid pointers/strides. The kernels
        # will never read from it when HAS_DRAFT_LOGITS=False.
        draft_logits = target_logits.new_empty(1, 1, 1)
    else:
        draft_vocab_size = draft_logits.size(-1)
        assert draft_vocab_size <= vocab_size
    # vLLM #61152 adds the draft width to each upstream kernel launch.
    draft_vocab_args = (draft_vocab_size,)
    draft_temp_kwargs = {"draft_temp_ptr": draft_temperature}

    # Compute the block-level logits stats, such as target argmax
    # (for greedy requests), and target max + softmax exponential
    # (for non-greedy requests).
    VOCAB_BLOCK_SIZE = 8192
    vocab_num_blocks = triton.cdiv(vocab_size, VOCAB_BLOCK_SIZE)
    padded_vocab_num_blocks = triton.next_power_of_2(vocab_num_blocks)
    target_local_argmax = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.int64)
    target_local_max = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)
    target_local_sumexp = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)
    draft_local_max = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)
    draft_local_sumexp = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)
    _compute_block_stats_kernel[(num_logits, vocab_num_blocks)](
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_local_max,
        draft_local_max.stride(0),
        draft_local_sumexp,
        draft_local_sumexp.stride(0),
        target_logits,
        target_logits.stride(0),
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        *draft_vocab_args,
        draft_logits_row_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        vocab_size,
        stats_num_logits,
        BLOCK_SIZE=VOCAB_BLOCK_SIZE,
        HAS_DRAFT_LOGITS=has_draft_logits,
        # TODO: Remove this workaround after the Triton Ascend AutoBlockify
        # bug for max-with-index reductions is fixed.
        has_auto_blockify_blacklist_op=True,
        **draft_temp_kwargs,
    )

    entropy_partials = None
    # With alpha=0 the threshold is constant; no vocabulary scan is needed.
    if use_entropy_verify and posterior_alpha > 0:
        entropy_partials = torch.empty_like(target_local_sumexp)
        _entropy_partials_kernel[(num_logits, vocab_num_blocks)](
            target_logits,
            target_logits.stride(0),
            target_local_max,
            target_local_sumexp,
            target_local_sumexp.stride(0),
            entropy_partials,
            expanded_idx_mapping,
            expanded_local_pos,
            temperature,
            vocab_size,
            vocab_num_blocks,
            num_speculative_steps,
            BLOCK_SIZE=VOCAB_BLOCK_SIZE,
            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            EPSILON=_ENTROPY_EPSILON,
        )

    if use_block_verification:
        cumulative_log_p = target_logits.new_empty(num_logits, dtype=torch.float32)
        _compute_cumulative_log_p_kernel[(num_reqs,)](
            cumulative_log_p,
            target_logits,
            target_logits.stride(0),
            target_local_max,
            target_local_max.stride(0),
            target_local_sumexp,
            target_local_sumexp.stride(0),
            draft_sampled,
            draft_logits,
            draft_logits.stride(0),
            draft_logits.stride(1),
            *draft_vocab_args,
            draft_logits_row_mapping,
            draft_local_max,
            draft_local_max.stride(0),
            draft_local_sumexp,
            draft_local_sumexp.stride(0),
            cu_num_logits,
            idx_mapping,
            temperature,
            vocab_num_blocks,
            PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
            HAS_DRAFT_LOGITS=has_draft_logits,
            num_warps=1,
            **draft_temp_kwargs,
        )
        if has_draft_logits:
            local_residual_mass = target_logits.new_empty(num_logits, vocab_num_blocks, dtype=torch.float32)
            if num_logits > 1:
                _compute_local_residual_mass_kernel[(num_logits - 1, vocab_num_blocks)](
                    local_residual_mass,
                    local_residual_mass.stride(0),
                    cumulative_log_p,
                    target_logits,
                    target_logits.stride(0),
                    target_local_max,
                    target_local_max.stride(0),
                    target_local_sumexp,
                    target_local_sumexp.stride(0),
                    draft_logits,
                    draft_logits.stride(0),
                    draft_logits.stride(1),
                    *draft_vocab_args,
                    draft_logits_row_mapping,
                    draft_local_max,
                    draft_local_max.stride(0),
                    draft_local_sumexp,
                    draft_local_sumexp.stride(0),
                    draft_sampled,
                    expanded_idx_mapping,
                    expanded_local_pos,
                    temperature,
                    vocab_size,
                    stats_num_logits,
                    vocab_num_blocks,
                    BLOCK_SIZE=VOCAB_BLOCK_SIZE,
                    PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
                    **draft_temp_kwargs,
                )
        else:
            local_residual_mass = None
    else:
        cumulative_log_p = None
        local_residual_mass = None

    # Sample up until the first rejected/bonus token, and store
    # the step.
    sampled = draft_sampled.new_empty(num_reqs, num_speculative_steps + 1, dtype=torch.int64)
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    target_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    draft_rejected_logsumexp = target_logits.new_empty(num_reqs, dtype=torch.float32)
    _probabilistic_rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        target_rejected_logsumexp,
        draft_rejected_logsumexp,
        target_logits,
        target_logits.stride(0),
        target_local_argmax,
        target_local_argmax.stride(0),
        target_local_max,
        target_local_max.stride(0),
        target_local_sumexp,
        target_local_sumexp.stride(0),
        draft_sampled,
        draft_logits,
        draft_logits.stride(0),
        draft_logits.stride(1),
        draft_vocab_size,
        draft_logits_row_mapping,
        draft_local_max,
        draft_local_max.stride(0),
        draft_local_sumexp,
        draft_local_sumexp.stride(0),
        cu_num_logits,
        idx_mapping,
        temperature,
        draft_temperature,
        seed,
        pos,
        synthetic_conditional_rates,
        cumulative_log_p,
        local_residual_mass,
        local_residual_mass.stride(0) if local_residual_mass is not None else 0,
        entropy_partials,
        vocab_num_blocks,
        PADDED_VOCAB_NUM_BLOCKS=padded_vocab_num_blocks,
        HAS_DRAFT_LOGITS=has_draft_logits,
        SYNTHETIC_MODE=synthetic_conditional_rates is not None,
        USE_BLOCK_VERIFICATION=use_block_verification,
        USE_ENTROPY_VERIFY=use_entropy_verify,
        POSTERIOR_THRESHOLD=posterior_threshold if use_entropy_verify else 1.0,
        POSTERIOR_ALPHA=posterior_alpha if use_entropy_verify else 0.0,
        NAN_SAFE=not vllm_version_is("0.36.0"),
        num_warps=1,
    )

    # Resample the rejected/bonus tokens.
    resample(
        sampled,
        num_sampled,
        target_logits,
        target_rejected_logsumexp,
        draft_logits,
        draft_rejected_logsumexp,
        cu_num_logits,
        expanded_idx_mapping,
        draft_sampled,
        temperature,
        seed,
        pos,
        has_draft_logits=has_draft_logits,
        draft_temperature=draft_temperature,
        cumulative_log_p=cumulative_log_p,
        use_block_verification=use_block_verification,
        draft_logits_row_mapping=draft_logits_row_mapping if has_draft_logits else None,
    )
    return sampled, num_sampled
