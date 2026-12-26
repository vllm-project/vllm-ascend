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

import torch
from torch._prims_common import reduction_dims
from vllm.model_executor.determinism.batch_invariant import mean_batch_invariant as upstream_mean


def mean_batch_invariant(
    input_: torch.Tensor,
    dim: list[int] | None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """NPU implementation of aten::mean.dim for batch-invariant inference."""
    output_dtype = dtype or input_.dtype
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if input_.ndim == 0 or input_.numel() == 0 or input_.dtype not in supported or output_dtype not in supported:
        # Calling torch.mean here would dispatch back to this function.
        out = input_.new_empty(0, dtype=output_dtype)
        return torch.ops.aten.mean.out(input_, dim, keepdim, dtype=dtype, out=out)

    dims = reduction_dims(input_.shape, dim)
    return upstream_mean(input_, dims, keepdim, dtype=torch.float32).to(output_dtype)
