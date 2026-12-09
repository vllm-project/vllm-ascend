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
"""fp8 lm_head / embedding weight-loading zero-fill compatibility patch.

Target: vllm.model_executor.layers.vocab_parallel_embedding.VocabParallelEmbedding.weight_loader
Why: Once lm_head is quantized to MXFP8 the param dtype becomes FLOAT8_E4M3FN, and the
     loader unconditionally runs ``param[loaded_weight.shape[0]:].data.fill_(0)`` at
     its end. The NPU aclnnInplaceFillScalar operator does not support fp8
     (EZ1001: Tensor self not implemented for DT_FLOAT8_E4M3FN), and it validates by
     dtype rather than by whether the slice is empty, so the engine fails to start
     even when there are no padding rows.
How: Wrap weight_loader on the vllm-ascend side. Only when the param dtype is fp8,
     fill_ is replaced by a zero-fill through a uint8 view (the fp8 bit pattern
     0x00 is +0.0). Non-fp8 dtypes keep the original implementation, the runtime
     hot path is not involved, and there is no behaviour change.
Future plan: This patch can be removed once CANN supports fp8 InplaceFillScalar, or
     once vLLM adds the dtype check inside the loader itself.
"""

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)

_orig_weight_loader = VocabParallelEmbedding.weight_loader
_orig_fill_ = torch.Tensor.fill_


def _fp8_safe_fill_(self, value):
    """fill_ for fp8 tensors: bypass aclnnInplaceFillScalar, unsupported on NPU.

    Note: torch.Tensor.fill_ has already been replaced by this function at this
    point, so the saved _orig_fill_ must be called (unbound call), otherwise it
    would recurse infinitely.
    """
    if value == 0:
        _orig_fill_(self.data.view(torch.uint8), 0)
        return self
    cpu = torch.full(self.shape, float(value), dtype=self.dtype)
    self.data.copy_(cpu.to(self.device))
    return self


def _fp8_safe_weight_loader(self, param, *args, **kwargs):
    if param.dtype not in _FP8_DTYPES:
        return _orig_weight_loader(self, param, *args, **kwargs)
    torch.Tensor.fill_ = _fp8_safe_fill_
    try:
        return _orig_weight_loader(self, param, *args, **kwargs)
    finally:
        torch.Tensor.fill_ = _orig_fill_


VocabParallelEmbedding.weight_loader = _fp8_safe_weight_loader
