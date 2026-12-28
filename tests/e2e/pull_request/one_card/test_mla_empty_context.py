# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Mixed-history MLA prefill on Ascend with concatenated Q/K and 12 local heads."""

import math

import torch
import torch_npu

from vllm_ascend.attention.mla_v1 import _mask_empty_context_lse


@torch.inference_mode()
def test_mla_empty_history_does_not_change_current_attention():
    heads, qk_dim, value_dim = 12, 192, 128
    query_ends = [2, 5, 9]
    history_size = 128
    kv_ends = [0, history_size, history_size]
    tokens = query_ends[-1]
    query = torch.zeros(tokens, heads, qk_dim, dtype=torch.bfloat16, device="npu")
    key = query.new_zeros(history_size, heads, qk_dim)
    value = query.new_full((history_size, heads, value_dim), 3.0)
    history, lse = torch_npu.npu_fused_infer_attention_score(
        query,
        key,
        value,
        num_heads=heads,
        num_key_value_heads=heads,
        input_layout="TND",
        sparse_mode=0,
        scale=qk_dim**-0.5,
        actual_seq_lengths=query_ends,
        actual_seq_lengths_kv=kv_ends,
        softmax_lse_flag=True,
    )
    if lse.ndim == 2:
        lse = lse.T.unsqueeze(-1)
    # Simulate reused storage even on CANN versions that initialize these rows.
    lse[: query_ends[0]].fill_(torch.nan)
    lse[query_ends[1] :].fill_(1000.0)
    _mask_empty_context_lse(lse, query_ends, kv_ends)

    # Equal prefix and history mass on the middle request. The other two
    # requests should retain exactly the prefix output.
    prefix = torch.ones_like(history, dtype=torch.float32)
    prefix_lse = torch.full_like(lse, math.log(history_size))
    merged, _ = torch_npu.npu_attention_update(
        (prefix_lse.flatten(), lse.flatten()),
        (prefix.view(-1, value_dim), history.float().view(-1, value_dim)),
        0,
    )
    expected = prefix.clone()
    expected[query_ends[0] : query_ends[1]] = 2.0
    torch.testing.assert_close(merged.view_as(prefix), expected, rtol=1e-5, atol=1e-5)
