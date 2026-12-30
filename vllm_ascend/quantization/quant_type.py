#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""Shared quantization enum definitions.

Keep this module lightweight and side-effect free so core runtime modules can
import QuantType without triggering heavy quantization package initialization.
"""

from enum import Enum


class QuantType(Enum):
    """Quantization type enum for MoE schemes."""

    NONE = 0  # No quantization
    W8A8 = 1  # W and A are INT8
    W4A8 = 2  # W is INT4, A is INT8
    W8A8MXFP = 3  # W and A are MXFP8
    W4A16 = 4  # W is INT4, A is BF16 or FP16
    W4A4MXFP = 5  # W and A are MXFP4
    W4A8MXFP = 6  # W is MXFP4, A is MXFP8
    W8A8FP = 7  # W and A are FP8
    W4A16MXFP = 8  # W is MXFP4, A is BF16 or FP16
    W8A8FP8_BLOCK = 9  # W and A are FP8 with 128x128 block-wise weight scales
    W8A16FP = 10  # W is FP8, A is BF16 or FP16
    W4A4HIF4 = 11  # W and A are HiFloat4
    W4A8HIF4MXFP8 = 12  # W is HiFloat4, A is MXFP8


# Quant types whose weight layouts the A5 MegaMoe (FUSED_MC2) operator supports.
A5_SUPPORT_MEGA_MOE_QUANT_TYPES = frozenset(
    {
        QuantType.W4A4MXFP,
        QuantType.W4A8MXFP,
        QuantType.W8A8MXFP,
    }
)

# Default mapping from MoE quantization type to DeepGEMM MegaMoE MMA mode.
DEEPGEMM_MEGA_MOE_MMA_TYPES: dict[QuantType, str] = {
    QuantType.W4A8MXFP: "fp8xfp4",
    QuantType.W8A8MXFP: "fp8xfp8",
    QuantType.W4A4MXFP: "fp4xfp4",
}

# All MMA modes supported by DeepGEMM MegaMoE per MoE quantization type.
DEEPGEMM_MEGA_MOE_SUPPORTED_MMA_TYPES: dict[QuantType, tuple[str, ...]] = {
    QuantType.W4A8MXFP: ("fp8xfp4",),
    QuantType.W8A8MXFP: ("fp8xfp8",),
    QuantType.W4A4MXFP: ("fp4xfp4", "fp4xfp4_full"),
}
