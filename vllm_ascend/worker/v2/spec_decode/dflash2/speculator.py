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
#

from typing import Any

import torch
import torch.nn.functional as F
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)


@triton.jit
def _selector_walk_kernel_ascend(
    scores_ptr,
    candidate_ptr,
    sample_pos_ptr,
    req_state_ptr,
    temperature_ptr,
    seeds_ptr,
    tokens_ptr,
    realized_scores_ptr,
    num_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SAMPLE_PROBABILISTIC: tl.constexpr,
    USE_FP64: tl.constexpr,
    tokens_stride: tl.constexpr = 0,
):
    """Ascend variant of upstream ``_selector_walk_kernel``.

    The upstream stable ``log1p(-u)`` helper avoids libdevice log1p and
    preserves the positive Gumbel tail for small uniform draws.
    The signature mirrors upstream so the shared ``CandidateSampler`` can
    call it unmodified:
    ``SAMPLE_PROBABILISTIC`` gates greedy vs. probabilistic, and ``USE_FP64``
    is rejected via ``tl.static_assert`` (NPU Triton has no fp64
    philox/rand path), matching the other vllm_ascend gumbel kernels.
    ``tokens_stride`` defaults to ``0`` (interpreted as ``num_steps``) for
    backward compatibility with upstream full-width callers and accepts the
    full ``draft_tokens.stride(0)`` when narrowed under dynamic SD.
    """
    tl.static_assert(not USE_FP64, "fp64 gumbel is not supported on NPU")
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    # Match upstream: a non-probabilistic draft is always greedy, regardless
    # of the request temperature
    effective_temp = temperature if SAMPLE_PROBABILISTIC else 0.0
    row_stride = tokens_stride if tokens_stride > 0 else num_steps
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(
            scores_ptr + score_base + offsets,
            mask=mask & valid,
            other=float("-inf"),
        ).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(
            candidate_ptr + candidate_base + offsets,
            mask=mask & valid,
            other=0,
        )

        if effective_temp == 0.0:
            # torch.argmax picks the first NaN even when another candidate is +inf.
            is_nan = scores != scores
            choice_scores = tl.where(tl.max(is_nan.to(tl.int32), axis=0) != 0, is_nan.to(tl.float32), scores)
        else:
            # Verification uses a probability-ratio test, so draft and target
            # draws must use independent noise streams, as in Ascend's sampler.
            position = tl.load(sample_pos_ptr + flat) - 1 + _DRAFT_NOISE_SALT
            # Int32 offsets select the 32-bit Philox counter path, which
            # consumes both halves of the seed.
            step_seed = spec_step_seed(seed, step)
            gumbel_seed = tl.randint(step_seed, position.to(tl.int32))
            uniform = tl_rand32(gumbel_seed, candidates.to(tl.int32), includes_zero=False)
            noise = -tl.log(-_log1p_neg_stable(uniform))
            sampled_scores = scores / effective_temp + noise
            # An all-NaN proposal ties at -inf and selects the first candidate.
            choice_scores = tl.where(sampled_scores == sampled_scores, sampled_scores, -float("inf"))

        _, index = tl.max(tl.where(mask, choice_scores, -float("inf")), axis=0, return_indices=True)
        tl.store(
            realized_scores_ptr + candidate_base + offsets,
            scores,
            mask=mask & valid,
        )
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + row * row_stride + step, token, mask=valid)
        previous = index


@triton.jit
def _cache_draft_logits_kernel_ascend(
    draft_logits_ptr,
    cached_candidate_ptr,
    candidate_ptr,
    scores_ptr,
    req_state_ptr,
    draft_logits_row_mapping_ptr,
    draft_logits_stride_0,
    draft_logits_stride_1,
    num_steps: tl.constexpr,
    cache_steps: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Scatter narrowed DFlash2 candidate scores into full-width draft-logits cache rows."""
    flat = tl.program_id(0)
    req_state = tl.load(req_state_ptr + flat)
    step = flat % num_steps
    offsets = tl.arange(0, BLOCK_K)
    row = draft_logits_row(req_state, draft_logits_row_mapping_ptr)
    mask = (row >= 0) & (offsets < top_k)
    candidate_base = flat * top_k
    # Keep full-width cache rows so a later wider pass clears every cached entry.
    cache_base = (row * cache_steps + step) * top_k
    old_token_ids = tl.load(cached_candidate_ptr + cache_base + offsets, mask=mask)
    logits_base = draft_logits_ptr + row * draft_logits_stride_0 + step * draft_logits_stride_1
    tl.store(logits_base + old_token_ids, -float("inf"), mask=mask)
    token_ids = tl.load(candidate_ptr + candidate_base + offsets, mask=mask)
    scores = tl.load(scores_ptr + candidate_base + offsets, mask=mask)
    tl.store(logits_base + token_ids, scores, mask=mask)
    tl.store(cached_candidate_ptr + cache_base + offsets, token_ids, mask=mask)


class AscendDFlash2Speculator(DFlash2Speculator, AscendDFlashSpeculator):
    """DFlash2 speculative drafter on Ascend NPUs.

    The common Ascend behavior is inherited from AscendDFlashSpeculator:
    the NPU attention-metadata building (build_draft_attn_metadatas), the
    aclgraph manager wiring (init_cudagraph_manager), KV-cache/slot bookkeeping
    (set_attn), and the propose wrapper. Placing DFlash2Speculator first in
    the MRO makes its ``__init__`` (selector buffers) and its
    ``_generate_draft`` override win: the
    candidate top-k, selector scoring, sequential path walk, and draft-logits
    scatter run instead of plain DFlash drafting -- including inside the
    aclgraph capture, which captures ``self._generate_draft``. Selector scoring
    inherits the upstream context-free call: any internal ACLGraphWrapper
    bypasses its own capture/replay, while device operations still participate
    in an active outer draft capture.
    """

    # The model's compute_candidates aligns DP rows and exchanges TopK
    # candidates directly, without going through sample_draft.
    _lmhead_tp_sample_draft_supported = True

    def _score_candidates(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        num_reqs, num_steps = candidate_ids.shape[:2]
        max_steps = getattr(self, "_max_speculative_steps", num_steps)
        num_query_per_req = (
            self._query_len_for_steps(num_steps) if self._can_narrow_draft_block() else self.num_query_per_req
        )
        anchor_token_ids = self.input_buffers.input_ids[: num_reqs * num_query_per_req : num_query_per_req]
        num_pad = max_steps - num_steps
        if num_pad == 0:
            return self.model.model.candidate_selector(candidate_ids, unary_logits, hidden_states, anchor_token_ids)
        # CandidateSelector is compiled for max_steps; each step only attends
        # to itself and its predecessor, so trailing zero-padding preserves
        # the leading num_steps scores without recompilation.
        scores = self.model.model.candidate_selector(
            F.pad(candidate_ids, (0, 0, 0, num_pad)),
            F.pad(unary_logits, (0, 0, 0, num_pad)),
            F.pad(hidden_states, (0, 0, 0, num_pad)),
            anchor_token_ids,
        )
        return scores[:, :num_steps]

    def _sample_candidates_narrowed(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        num_reqs: int,
        num_steps: int,
    ) -> None:
        candidate_ids = candidate_ids.contiguous()
        sample_pos = self.sample_pos.contiguous()
        idx_mapping = self.sample_idx_mapping.contiguous()
        block_k = triton.next_power_of_2(self.top_k)
        draft_tokens = getattr(self, "_full_draft_tokens", self.draft_tokens)
        _selector_walk_kernel_ascend[(num_reqs,)](
            scores.contiguous(),
            candidate_ids,
            sample_pos,
            idx_mapping,
            self.temperature,
            self.seeds,
            draft_tokens,
            self.candidate_sampler.scores,
            num_steps=num_steps,
            top_k=self.top_k,
            BLOCK_K=block_k,
            SAMPLE_PROBABILISTIC=self.draft_logits is not None,
            USE_FP64=self.use_fp64_gumbel,
            tokens_stride=draft_tokens.stride(0),
            num_warps=1,
        )
        if self.draft_logits is not None:
            _cache_draft_logits_kernel_ascend[(num_reqs * num_steps,)](
                self.draft_logits.values,
                self.candidate_sampler.cached_candidate_ids,
                candidate_ids,
                self.candidate_sampler.scores,
                idx_mapping,
                self.draft_logits.row_mapping,
                self.draft_logits.values.stride(0),
                self.draft_logits.values.stride(1),
                num_steps=num_steps,
                cache_steps=self.candidate_sampler.num_steps,
                top_k=self.top_k,
                BLOCK_K=block_k,
                num_warps=1,
            )

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        num_steps = self.num_speculative_steps
        if self._can_narrow_draft_block():
            # Record the active block width inside each FULL graph so one
            # compiled DFlash2 backbone serves every dynamic-SD width.
            inner_model = getattr(self.model, "model", None)
            set_block_size = getattr(inner_model, "set_draft_block_size", None)
            if set_block_size is not None:
                set_block_size(self._query_len_for_steps(num_steps))
        max_steps = getattr(self, "_max_speculative_steps", num_steps)
        if num_steps == max_steps:
            super()._generate_draft(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            return
        last_hidden_states = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * num_steps
        hidden_states = last_hidden_states[self.sample_indices[:num_sample]].view(num_reqs, num_steps, -1)
        candidate_ids, unary_logits = self.model.compute_candidates(hidden_states.flatten(0, 1))
        candidate_ids = candidate_ids.view(num_reqs, num_steps, self.top_k)
        unary_logits = unary_logits.view_as(candidate_ids)
        scores = self._score_candidates(candidate_ids, unary_logits, hidden_states)
        self._sample_candidates_narrowed(candidate_ids, scores, num_reqs, num_steps)
        if self.enable_adaptive_verification:
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores.view(-1, self.top_k)[:num_sample],
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )
