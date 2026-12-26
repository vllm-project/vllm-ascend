# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/block_table.py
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
from collections.abc import Sequence

import torch
from vllm.platforms import current_platform
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.worker.gpu import buffer_utils
from vllm.v1.worker.gpu.buffer_utils import NonUvaBuffer


def _int64_storage(tensor: torch.Tensor) -> torch.Tensor:
    """View a uint64 tensor as int64 so NPU copy kernels accept it."""
    if tensor.dtype == torch.uint64:
        return tensor.view(torch.int64)
    return tensor


class AscendNonUvaBuffer(NonUvaBuffer):
    """NonUvaBuffer that allocates and copies uint64 through int64 storage."""

    def __init__(self, size: int | Sequence[int], dtype: torch.dtype):
        if dtype != torch.uint64:
            super().__init__(size, dtype)
            return
        pin_memory = is_pin_memory_available()
        self.cpu = torch.zeros(size, dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.np = self.cpu.numpy()
        self._uva = torch.zeros(size, dtype=torch.int64, device=current_platform.device_type).view(torch.uint64)

    def uva(self, n: int | None = None) -> torch.Tensor:
        if self._uva.dtype != torch.uint64:
            return super().uva(n)
        dst = self._uva if n is None else self._uva[:n]
        src = self.cpu if n is None else self.cpu[:n]
        _int64_storage(dst).copy_(_int64_storage(src), non_blocking=True)
        return dst


buffer_utils.NonUvaBuffer = AscendNonUvaBuffer
