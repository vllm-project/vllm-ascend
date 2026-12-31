# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/spec_decode/gemma4/speculator.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Ascend Gemma4 MTP speculator for Model Runner V2."""

from copy import copy

import torch
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.worker.v2.spec_decode.draft_metadata import prepare_draft_fia_lengths
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


class AscendGemma4Speculator(AscendTargetDependentARSpeculator, Gemma4Speculator):
    """Recombines the two methods both bases define (draft config, draft load)."""

    _fia_layers: frozenset[str] | None = None

    def set_attn(self, *args, **kwargs) -> None:
        super().set_attn(*args, **kwargs)
        # FA3 manages its own device metadata. Keep the host update path active
        # for sliding-window FIA even when another draft group uses FA3.
        self._fia_layers = frozenset(
            name
            for groups in self.attn_groups
            for group in groups
            if issubclass(group.backend, AscendAttentionBackend)
            for name in group.layer_names
        )
        if self._fia_layers and self._fia_layers < self.draft_attn_layer_names:
            self.attn_architecture = "GQA"

    def _fia_metadata(self, attn_metadata):
        if attn_metadata is None or self._fia_layers is None:
            return attn_metadata
        return {name: meta for name, meta in attn_metadata.items() if name in self._fia_layers}

    def _calc_next_seq_lens_cpu(self, seq_lens_cpu, num_reqs, num_reqs_padded, step):
        # Avoid D2H sync during ACLGraph capture; runtime replay overwrites FIA lengths.
        is_capturing = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing() is True:
            return super()._calc_next_seq_lens_cpu(seq_lens_cpu, num_reqs, num_reqs_padded, 0)
        # Copy rejection-adjusted device seq_lens prepared by _prepare_decode_inputs so
        # FIA layers see the same valid context as FA3 layers.
        kv_lens, _ = prepare_draft_fia_lengths(self, num_reqs, num_reqs_padded)
        return kv_lens

    def _update_decode_attn_metadata(self, attn_metadata, step, num_reqs=None):
        fia_metadata = self._fia_metadata(attn_metadata)
        if not fia_metadata:
            return
        # Gemma4 drafts are query-only and never append to the target KV.
        super()._update_decode_attn_metadata(fia_metadata, 0, num_reqs)

    def build_fia_params(self, num_reqs_padded, draft_attn_metadata, is_draft_model_prefill, *, num_tokens=None):
        fia_metadata = self._fia_metadata(draft_attn_metadata)
        if not fia_metadata:
            return []
        # Each captured draft step reads the same target lengths and block tables.
        params = super().build_fia_params(num_reqs_padded, fia_metadata, True, num_tokens=num_tokens)
        return params if is_draft_model_prefill else params * (self.num_speculative_steps - 1)

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp=None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs=None,
        skip_sample: bool = False,
    ):
        if attn_metadata and any(
            getattr(metadata, "attn_state", None) == AscendAttentionState.PrefillNoCache
            for metadata in attn_metadata.values()
        ):
            attn_metadata = {
                name: copy(metadata) if metadata is not None else None for name, metadata in attn_metadata.items()
            }
            for metadata in attn_metadata.values():
                if getattr(metadata, "attn_state", None) == AscendAttentionState.PrefillNoCache:
                    metadata.attn_state = AscendAttentionState.PrefillCacheHit
        super()._prefill(
            num_reqs,
            num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
            mm_inputs,
            skip_sample,
        )

    def _create_draft_vllm_config(self) -> VllmConfig:
        draft_vllm_config = super()._create_draft_vllm_config()
        return replace(
            draft_vllm_config,
            parallel_config=replace(
                draft_vllm_config.parallel_config,
                prefill_context_parallel_size=1,
                enable_expert_parallel=False,
                enable_eplb=False,
            ),
        )
