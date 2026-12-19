# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#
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
"""Patch vLLM's HierarchicalLMHead sparse scoring to use the fused Ascend Triton kernel."""

import importlib

from vllm.triton_utils import HAS_TRITON


def apply_hierarchical_lm_head_patch() -> bool:
    """Replace vLLM's compiled ``selected_logits`` with the fused Ascend Triton kernel.

    Returns ``True`` if the patch was applied, or ``False`` if Triton or the
    upstream ``hierarchical_lm_head`` module is unavailable in this environment.
    """
    if not HAS_TRITON:
        return False
    try:
        hierarchical_lm_head = importlib.import_module(
            "vllm.model_executor.layers.hierarchical_lm_head"
        )
    except ImportError:
        return False

    from vllm_ascend.ops.triton.spec_decode.hierarchical_lm_head import selected_logits

    setattr(hierarchical_lm_head, "selected_logits", selected_logits)
    return True


apply_hierarchical_lm_head_patch()
