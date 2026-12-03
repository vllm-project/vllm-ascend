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
"""Lightweight input contract shared by quantization and MoE modules."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PreparedLinearInput:
    """Quantized input prepared before a multistream scheduling barrier."""

    quantized: torch.Tensor
    scale: torch.Tensor | None
    output_dtype: torch.dtype

    @property
    def ndim(self) -> int:
        return self.quantized.ndim

    def is_contiguous(self) -> bool:
        # Values and scales live in separate tensors. Upstream linear layers
        # may flatten a contiguous Tensor, while this pair must stay together
        # until the quantization method consumes it.
        return False
