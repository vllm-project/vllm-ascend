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
from vllm.v1.outputs import LogprobsTensors

from vllm_ascend.ops.triton.sample.fill_logprob_token_idx import fill_logprob_token_ids
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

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
    # Widen to int64 so `req_idx * logits_stride` (= vocab_size) does not
    # overflow int32 for large prefill batches; matches gumbel.py /
    # categorical_sample.py.
    req_idx = tl.program_id(0).to(tl.int64)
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


@triton.jit(do_not_specialize=["batch_size", "rows_per_core"])
def _ranks_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    vocab_size,
    batch_size,
    rows_per_core,
    BLOCK_SIZE: tl.constexpr,
):
    # Widen to int64 so the per-row `req_idx * logits_stride` (= vocab_size)
    # does not overflow int32 for large prefill batches; matches gumbel.py /
    # categorical_sample.py. core_id feeds start_row -> range -> req_idx.
    core_id = tl.program_id(0).to(tl.int64)

    start_row = core_id * rows_per_core
    end_row = start_row + rows_per_core

    for req_idx in range(start_row, end_row):
        if req_idx < batch_size:
            row_ptr = logits_ptr + req_idx * logits_stride

            token_id = tl.load(token_ids_ptr + req_idx)
            x = tl.load(row_ptr + token_id)

            n_vec = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
            for i in range(0, vocab_size, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
                n_vec += (logits >= x).to(tl.int32)
            n = tl.sum(n_vec)
            tl.store(output_ptr + req_idx, n)


def compute_topk_scores(
    logits: torch.Tensor,
    num_logprobs: int,
    sampled_token_ids: torch.Tensor,
    cu_num_logits: list[int] | torch.Tensor | None = None,
    logprob_token_ids_state=None,
    expanded_idx_mapping: torch.Tensor | None = None,
    max_per_req_token_ids: int = 0,
    logits_mode: bool = False,
) -> LogprobsTensors:
    assert num_logprobs >= 0
    batch_size, vocab_size = logits.shape
    topk_indices = torch.topk(logits, num_logprobs, dim=-1).indices if num_logprobs > 0 else None

    # Fast path when the batch has no custom token IDs.
    if max_per_req_token_ids == 0:
        logprob_token_ids = sampled_token_ids.unsqueeze(-1)
        if topk_indices is not None:
            logprob_token_ids = torch.cat((logprob_token_ids, topk_indices), dim=1)
        valid_mask = None
    else:
        assert logprob_token_ids_state is not None
        assert expanded_idx_mapping is not None
        if topk_indices is not None:
            topk_indices = topk_indices.to(torch.int32)
        # Upstream names the device-visible buffers .gpu.
        logprob_token_ids, valid_mask = fill_logprob_token_ids(
            sampled_token_ids,
            topk_indices,
            expanded_idx_mapping,
            num_per_req_token_ids=logprob_token_ids_state.num_token_ids.gpu,
            per_req_token_ids=logprob_token_ids_state.token_ids.gpu,
            max_per_req_token_ids=max_per_req_token_ids,
        )
    if logits_mode:
        scores = logits.gather(-1, logprob_token_ids).to(torch.float32)
    else:
        scores = compute_token_logprobs(logits, logprob_token_ids)
    if valid_mask is not None:
        scores = scores.masked_fill(~valid_mask, float("-inf"))

    token_ranks = torch.empty(
        batch_size,
        dtype=torch.int64,
        device=logits.device,
    )

    vec_core = get_vectorcore_num()
    NUM_CORES = min(batch_size, vec_core)

    rows_per_core = triton.cdiv(batch_size, NUM_CORES)
    BLOCK_SIZE = 8192
    grid = (NUM_CORES,)
    _ranks_kernel[grid](
        token_ranks,
        logits,
        logits.stride(0),
        sampled_token_ids,
        vocab_size,
        batch_size,
        rows_per_core,
        BLOCK_SIZE=BLOCK_SIZE,
        multibuffer=False,
    )

    is_tensor = isinstance(cu_num_logits, torch.Tensor)
    return LogprobsTensors(
        logprob_token_ids=logprob_token_ids,
        logprobs=scores,
        selected_token_ranks=token_ranks,
        cu_num_generated_tokens=None if is_tensor else cu_num_logits,
        cu_num_generated_tokens_tensor=cu_num_logits if is_tensor else None,
    )
