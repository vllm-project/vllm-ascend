# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/logprob.py.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

import torch
from vllm.triton_utils import tl, triton

_LOG_SOFTMAX_VOCAB_BLOCK = 15 * 1024  # Tuned for the UB budget with multibuffer disabled.
_MAX_TOPK_BLOCK = 8192


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk_ids_stride,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    TOPK_BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    row_ptr = logits_ptr + req_idx * logits_stride

    max_val = float("-inf")
    se = 0.0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        logits = logits.to(tl.float32)
        new_max = tl.maximum(max_val, tl.max(logits), propagate_nan=tl.PropagateNan.ALL)
        # An all-masked prefix contributes zero until a finite tile arrives.
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        se = se * tl.exp(max_val - safe_max) + tl.sum(tl.exp(logits - safe_max))
        max_val = new_max
    lse = tl.log(se)

    for candidate_start in range(0, topk, TOPK_BLOCK_SIZE):
        candidate_offsets = candidate_start + tl.arange(0, TOPK_BLOCK_SIZE)
        candidate_mask = candidate_offsets < topk
        candidate_ids = tl.load(
            topk_ids_ptr + req_idx * topk_ids_stride + candidate_offsets, mask=candidate_mask, other=0
        )

        candidate_logits = tl.load(row_ptr + candidate_ids, mask=candidate_mask)
        candidate_logits = candidate_logits.to(tl.float32)
        token_logprobs = candidate_logits - lse - max_val
        tl.store(output_ptr + req_idx * topk + candidate_offsets, token_logprobs, mask=candidate_mask)


def compute_token_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    batch_size, vocab_size = logits.shape
    token_ids = token_ids.to(torch.int64)
    num_logprobs = token_ids.shape[1]
    logprobs = logits.new_empty((batch_size, num_logprobs), dtype=torch.float32)
    _topk_log_softmax_kernel[(batch_size,)](
        logprobs,
        logits,
        logits.stride(0),
        token_ids,
        token_ids.stride(0),
        num_logprobs,
        vocab_size,
        BLOCK_SIZE=_LOG_SOFTMAX_VOCAB_BLOCK,
        TOPK_BLOCK_SIZE=min(max(triton.next_power_of_2(num_logprobs), 2), _MAX_TOPK_BLOCK),
        multibuffer=False,
    )
    return logprobs
