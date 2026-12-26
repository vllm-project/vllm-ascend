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
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import _DRAFT_NOISE_SALT, _log1p_neg_stable, spec_step_seed, tl_rand32
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from vllm_ascend.ops.triton.spec_decode.dflash2_selector_walk import dflash2_fused_score_walk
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
):
    """Ascend variant of upstream ``_selector_walk_kernel``.

    The upstream stable ``log1p(-u)`` helper avoids libdevice log1p and
    preserves the positive Gumbel tail for small uniform draws.
    The signature mirrors upstream so the shared ``CandidateSampler`` can
    call it unmodified:
    ``SAMPLE_PROBABILISTIC`` gates greedy vs. probabilistic, and ``USE_FP64``
    is rejected via ``tl.static_assert`` (NPU Triton has no fp64
    philox/rand path), matching the other vllm_ascend gumbel kernels.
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
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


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

    def _generate_draft(
        self,
        num_reqs: int,
        num_tokens_padded: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        # Delegate to DFlash2Speculator when an instance overrides _score_candidates,
        # runs on CPU in unit tests, or enables draft watermarking over full [B, L, K, K] scores.
        if (
            "_score_candidates" in self.__dict__
            or self.device.type == "cpu"
            or (self.draft_logits is not None and self.draft_watermarker is not None)
        ):
            super()._generate_draft(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            return

        model_output = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_steps = self.num_speculative_steps
        num_sample = num_reqs * num_steps
        hidden_states = model_output[self.sample_indices[:num_sample]].view(num_reqs, num_steps, -1)
        candidate_ids, unary_logits = self.model.compute_candidates(self.to_head_dtype(hidden_states.flatten(0, 1)))
        candidate_ids = candidate_ids.view(num_reqs, num_steps, self.top_k)
        unary_logits = unary_logits.view_as(candidate_ids)

        selector = self.model.model.candidate_selector
        projected_hidden = selector.hidden_projection(hidden_states.flatten(0, 1)).view(num_reqs, num_steps, -1)
        anchor_token_ids = self.input_buffers.input_ids[: num_reqs * self.num_query_per_req : self.num_query_per_req]
        idx_mapping = self.sample_idx_mapping.contiguous()
        cand_contig = dflash2_fused_score_walk(
            predecessor_codebook=selector.predecessor_codebook,
            successor_codebook=selector.successor_codebook,
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            projected_hidden=projected_hidden,
            anchor_token_ids=anchor_token_ids,
            sample_pos=self.sample_pos,
            req_state_idx=idx_mapping,
            temperature=self.temperature,
            seeds=self.seeds,
            draft_tokens=self.draft_tokens,
            realized_scores=self.candidate_sampler.scores,
            sample_probabilistic=self.draft_logits is not None,
            use_fp64=self.use_fp64_gumbel,
        )
        if self.draft_logits is not None:
            self.candidate_sampler._cache_draft_logits(
                cand_contig,
                num_sample,
                idx_mapping,
                self.draft_logits,
            )
        if self.enable_adaptive_verification:
            self._maybe_predict_acceptance(
                self.candidate_sampler.scores[:num_reqs].flatten(0, 1),
                self.sample_idx_mapping[:num_sample],
                self.sample_col[:num_sample],
            )
