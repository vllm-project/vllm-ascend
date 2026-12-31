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

from vllm.config import VllmConfig, replace
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


_FA3_BACKEND_FULL_CLS_NAME = (
    "vllm_ascend.attention.flash_attention_v3",
    "AscendFlashAttentionBackend",
)


class AscendGemma4Speculator(AscendTargetDependentARSpeculator, Gemma4Speculator):
    """Recombines the two methods both bases define (draft config, draft load).

    All Gemma 4 MTP draft layers (SWA and full) must use FA3, which supports
    device-side in-place draft decode metadata updates and fused multi-step
    ACLGraph replay.
    """

    def set_attn(self, *args, **kwargs) -> None:
        super().set_attn(*args, **kwargs)
        non_fa3_backends = sorted(
            {
                group.backend.__name__
                for groups in self.attn_groups
                for group in groups
                if group.backend.full_cls_name() != _FA3_BACKEND_FULL_CLS_NAME
            }
        )
        if self.attn_architecture != "FA3" or non_fa3_backends:
            raise ValueError(
                "AscendGemma4Speculator requires all Gemma 4 draft attention layers to use FA3 "
                f"(flash_attn_npu_3), but got attn_architecture={self.attn_architecture!r} "
                f"and non-FA3 backend(s)={non_fa3_backends}."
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
