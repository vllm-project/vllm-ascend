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

import torch.nn as nn
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import logger
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


class AscendGemma4Speculator(AscendTargetDependentARSpeculator, Gemma4Speculator):
    """Recombines the two methods both bases define (draft config, draft load)."""

    _mixed_fia_layers: frozenset[str] = frozenset()

    def set_attn(self, *args, **kwargs) -> None:
        super().set_attn(*args, **kwargs)
        # FA3 manages its own device metadata. Keep the host update path active
        # for sliding-window FIA even when the first draft group uses FA3.
        fia_layers = {
            name
            for groups in self.attn_groups
            for group in groups
            if group.backend is AscendAttentionBackend
            for name in group.layer_names
        }
        self._mixed_fia_layers = frozenset(fia_layers) if fia_layers < self.draft_attn_layer_names else frozenset()
        if self._mixed_fia_layers:
            self.attn_architecture = "GQA"

    def _update_decode_attn_metadata(self, attn_metadata, step, num_reqs=None):
        if self._mixed_fia_layers and attn_metadata is not None:
            attn_metadata = {name: meta for name, meta in attn_metadata.items() if name in self._mixed_fia_layers}
            # Gemma4 drafts are query-only and never append to the target KV.
            step = 0
        super()._update_decode_attn_metadata(attn_metadata, step, num_reqs)

    def build_fia_params(self, num_reqs_padded, draft_attn_metadata, is_draft_model_prefill, *, num_tokens=None):
        if not self._mixed_fia_layers:
            return super().build_fia_params(
                num_reqs_padded, draft_attn_metadata, is_draft_model_prefill, num_tokens=num_tokens
            )
        # Each captured draft step reads the same target lengths and block tables.
        fia_metadata = {name: meta for name, meta in draft_attn_metadata.items() if name in self._mixed_fia_layers}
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

    if vllm_version_is("0.35.0"):

        def _setup_gemma4_kv_sharing(
            self,
            model: nn.Module,
            target_attn_layer_names: set[str],
        ) -> None:
            # The release runner resolves targets after constructing attention.
            super()._setup_gemma4_kv_sharing(model, target_attn_layer_names)
            self._sync_kv_sharing_target_to_impl(model)

    def _sync_kv_sharing_target_to_impl(self, draft_model: nn.Module) -> None:
        """Propagate the late-bound KV-sharing target onto the Ascend attention impls."""
        synced = 0
        total = 0
        for layer in getattr(draft_model.model, "layers", []):
            attn = getattr(getattr(layer, "self_attn", None), "attn", None)
            if attn is None:
                continue
            total += 1
            target = getattr(attn, "kv_sharing_target_layer_name", None)
            impl = getattr(attn, "impl", None)
            if target is not None and impl is not None:
                impl.kv_sharing_target_layer_name = target
                synced += 1
        logger.info(
            "Gemma4 MTP: propagated KV-sharing target to %d/%d draft layers.",
            synced,
            total,
        )
