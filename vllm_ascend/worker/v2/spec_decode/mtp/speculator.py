# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
# AscendMTPSpeculator layers the shared Ascend draft loop
# (AscendTargetDependentARSpeculator) on upstream MTPSpeculator. All MLA-specific
# handling lives in the base, gated by is_mla.
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import AscendTargetDependentARSpeculator


class _MTPPrefill(MTPSpeculator):
    """Consume compact draft outputs inside the Ascend metadata and LM-head scopes."""

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        skip_sample: bool = False,
    ) -> None:
        predictor = getattr(self.model, "model", None)
        # The attention graph and distributed MoE metadata describe the full
        # batch. Only plain TP can consume fewer rows without changing them.
        parallel = self.vllm_config.parallel_config
        if (
            skip_sample
            or not 0 < num_reqs < num_tokens
            or not hasattr(predictor, "active_prefill_rows")
            or predictor.prefill_rows is not self.last_token_indices
            or cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
            or parallel.data_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or parallel.prefill_context_parallel_size != 1
            or parallel.decode_context_parallel_size != 1
            or parallel.enable_expert_parallel
            or parallel.use_sequence_parallel_moe
            or parallel.enable_eplb
            or self.vllm_config.lora_config is not None
            or self.pcp_manager is not None
        ):
            return super()._prefill(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )

        # Capture the descriptor's capacity, never the live request count.
        # Replay reads the same buffer updated in place after rejection.
        rows = predictor.prefill_rows[:num_reqs]
        positions = self.input_buffers.positions.index_select(0, rows)
        sample_src_positions = positions + 1
        predictor.active_prefill_rows = rows
        try:
            logits_hidden, feedback = self._run_model(
                num_tokens, attn_metadata, slot_mappings, num_tokens_across_dp, cudagraph_runtime_mode, mm_inputs
            )
        finally:
            predictor.active_prefill_rows = None

        # Both outputs are in request order. Upstream _prefill would gather
        # them again using indices into the original, longer token batch.
        assert logits_hidden.shape[0] == feedback.shape[0] == num_reqs
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            logits_hidden,
            sample_src_positions,
            self.idx_mapping[:num_reqs],
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )
        self.hidden_states[:num_reqs] = feedback
        self.input_buffers.positions[:num_reqs] = positions
        self.sample_src_positions[:num_reqs] = sample_src_positions


class AscendMTPSpeculator(AscendTargetDependentARSpeculator, _MTPPrefill):
    """Apply Ascend's shared prefill setup before the MTP-specific output selection."""
