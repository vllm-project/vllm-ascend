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

from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.msa import msa_m3_index_topk as msa_module


class _NoOpKernel:
    def __getitem__(self, _grid):
        def _launch(*args, **kwargs):
            return None

        return _launch


def test_minimax_m3_index_topk_preallocated_out_when_max_block_lt_topk():
    """Preallocated `out` must not crash when `max_block < topk` and must pad tail with -1."""
    num_idx_heads, total_q, max_block, topk = 2, 4, 5, 16
    torch.manual_seed(0)
    score = torch.randn((num_idx_heads, total_q, max_block), dtype=torch.float32)
    cu_seqlens_q = torch.tensor([0, total_q], dtype=torch.int32)
    prefix_lens = torch.tensor([128 * 2], dtype=torch.int32)
    out_buf = torch.full((num_idx_heads, total_q + 2, topk), 99, dtype=torch.int32)

    with (
        patch.object(msa_module, "_prefill_index_score_prepare_for_topk_kernel", _NoOpKernel()),
        patch.object(msa_module, "_topk_index_mask_invalid_prefill_kernel", _NoOpKernel()),
    ):
        ref = msa_module.minimax_m3_index_topk(
            score.clone(),
            cu_seqlens_q,
            prefix_lens,
            max_query_len=total_q,
            topk=topk,
            init_blocks=1,
            local_blocks=1,
            out=None,
        )
        act = msa_module.minimax_m3_index_topk(
            score.clone(),
            cu_seqlens_q,
            prefix_lens,
            max_query_len=total_q,
            topk=topk,
            init_blocks=1,
            local_blocks=1,
            out=out_buf,
        )

    assert act.data_ptr() == out_buf.data_ptr()
    assert act.shape == (num_idx_heads, total_q, topk)
    assert torch.equal(act, ref)
    assert (act[..., max_block:] == -1).all()
    assert (out_buf[:, total_q:, :] == 99).all()
