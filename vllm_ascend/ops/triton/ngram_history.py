# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused n-gram history preparation for Ascend."""

import torch
from vllm.triton_utils import tl, triton

_HISTORY_BLOCK_SIZE = 64


@triton.jit(do_not_specialize=["num_reqs", "rows", "token_stride", "request_stride", "eos"])
def _ngram_history_kernel(
    token_ids,
    committed,
    requests,
    context,
    num_reqs,
    rows,
    token_stride,
    request_stride,
    eos,
    HISTORY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offset // HISTORY
    active = row < num_reqs
    safe_row = tl.where(active, row, 0)
    slot = tl.load(requests + safe_row * request_stride, active, other=0).to(tl.int64)
    start = tl.load(committed + slot, active, other=0).to(tl.int64)
    position = start + offset % HISTORY - HISTORY
    token = tl.load(
        token_ids + slot * token_stride + tl.maximum(position, 0),
        active & (position >= 0),
        other=eos,
    )
    tl.store(context + offset, token, row < rows)


def build_ngram_history(
    token_ids: torch.Tensor,
    committed: torch.Tensor,
    requests: torch.Tensor,
    context: torch.Tensor,
    num_reqs: int,
    eos: int,
) -> torch.Tensor:
    """Gather history and EOS padding into the fixed-address context buffer."""
    _ngram_history_kernel[(triton.cdiv(context.numel(), _HISTORY_BLOCK_SIZE),)](
        token_ids,
        committed,
        requests,
        context,
        num_reqs,
        context.shape[0],
        token_ids.stride(0),
        requests.stride(0),
        eos,
        context.shape[1],
        _HISTORY_BLOCK_SIZE,
    )
    return context
