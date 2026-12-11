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
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

from vllm_ascend.ops.triton.spec_decode.dflash_candidate_sampler import (
    _selector_walk_kernel_ascend,
    sample_dflash_candidates,
)
from vllm_ascend.worker.v2.spec_decode.dflash.speculator import (
    AscendDFlashSpeculator,
)

__all__ = ["AscendDFlash2Speculator", "_selector_walk_kernel_ascend"]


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

    def _can_narrow_draft_block(self) -> bool:
        if not super()._can_narrow_draft_block():
            return False
        # Dynamic narrowing uses DFlash2's conv/selector path; subclasses with a
        # custom candidate preparer (e.g. DSpine) keep full width.
        return getattr(type(self), "_prepare_candidates", None) is getattr(
            DFlash2Speculator, "_prepare_candidates", None
        )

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
        draft_tokens = getattr(self, "_full_draft_tokens", self.draft_tokens)
        sample_dflash_candidates(
            candidate_ids=candidate_ids,
            scores=scores,
            sample_pos=self.sample_pos,
            idx_mapping=self.sample_idx_mapping,
            temperature=self.temperature,
            seeds=self.seeds,
            draft_tokens=draft_tokens,
            realized_scores=self.candidate_sampler.scores,
            num_reqs=num_reqs,
            num_steps=num_steps,
            top_k=self.top_k,
            cached_candidate_ids=self.candidate_sampler.cached_candidate_ids,
            cache_steps=self.candidate_sampler.num_steps,
            draft_logits=self.draft_logits.values if self.draft_logits is not None else None,
            draft_logits_row_mapping=self.draft_logits.row_mapping if self.draft_logits is not None else None,
            use_fp64=self.use_fp64_gumbel,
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
        if not self._can_narrow_draft_block():
            super()._generate_draft(
                num_reqs,
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            return
        num_steps = self.num_speculative_steps
        # Record the active block width inside each FULL graph so one
        # compiled DFlash2 backbone serves every dynamic-SD width, and route
        # all dynamic-SD widths (including startup warmup at max_steps)
        # through sample_dflash_candidates so both kernels compile once at
        # startup.
        inner_model = getattr(self.model, "model", None)
        set_block_size = getattr(inner_model, "set_draft_block_size", None)
        if set_block_size is not None:
            set_block_size(self._query_len_for_steps(num_steps))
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
