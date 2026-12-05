# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/spec_decode/eagle.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
from dataclasses import fields

from vllm.config import VllmConfig, replace
from vllm.config.parallel import EPLBConfig
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


def _zero_redundant_experts(eplb_config: EPLBConfig) -> EPLBConfig:
    """Copy ``eplb_config`` with ``num_redundant_experts`` forced to zero.

    Only dataclass fields are carried over, so non-field bookkeeping attributes
    on the source are dropped. Ascend's ``ParallelConfig`` post-init hook tags
    the shared ``EPLBConfig`` with ``_vllm_ascend_eplb_auto_selected`` during
    dynamic-EPLB setup, and ``vllm.config.replace`` refuses to walk such keys.
    """
    copied = {f.name: getattr(eplb_config, f.name) for f in fields(EPLBConfig)}
    copied["num_redundant_experts"] = 0
    return EPLBConfig(**copied)


class AscendEagleSpeculator(AscendTargetDependentARSpeculator, EagleSpeculator):
    """Ascend Eagle speculator: the NPU loop from AscendTargetDependentARSpeculator
    layered on upstream EagleSpeculator (flat/GQA attention)."""

    def _create_draft_vllm_config(self) -> VllmConfig:
        # EAGLE draft models are dense even when the target is an MoE model.
        # The base swaps in the draft model config without re-validating it;
        # the draft-only settings on top turn EP/EPLB off (no experts).
        draft_vllm_config = super()._create_draft_vllm_config()
        draft_vllm_config.parallel_config = replace(
            draft_vllm_config.parallel_config,
            enable_expert_parallel=False,
            enable_eplb=False,
            # ParallelConfig rejects a non-zero redundancy once EPLB is off.
            eplb_config=_zero_redundant_experts(
                draft_vllm_config.parallel_config.eplb_config
            ),
        )
        return draft_vllm_config
