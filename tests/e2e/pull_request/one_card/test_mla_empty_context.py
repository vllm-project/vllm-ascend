# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Mixed-history MLA prefill on Ascend with concatenated Q/K and 12 local heads."""

import math

import pytest
import torch
import torch_npu

from vllm_ascend.attention.mla_v1 import MLAPrefillFlashAttn, _mask_empty_context_lse
from vllm_ascend.attention.utils import get_mla_prefill_ops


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


@torch.inference_mode()
def test_flash_attn_initializes_empty_history_rows():
    # Only the middle request has history. Check the raw kernel result before any merge.
    heads, qk_dim, value_dim = 12, 192, 128
    ops = get_mla_prefill_ops(require_head_dim_v=True)
    if ops is None:
        pytest.skip("MLA FlashAttn requires CANN flash_attn_metadata with head_dim_v")
    flash = MLAPrefillFlashAttn(*ops, heads, qk_dim, value_dim)
    cu_q = torch.tensor([0, 2, 5, 9], dtype=torch.int32, device="npu")
    cu_kv = torch.tensor([0, 0, 128, 128], dtype=torch.int32, device="npu")
    plan, attrs = flash.plan(cu_q, cu_kv, 4, 128, mask_mode=0)
    query = torch.zeros(9, heads, qk_dim, dtype=torch.bfloat16, device="npu")
    key = query.new_zeros(128, heads, qk_dim)
    value = query.new_full((128, heads, value_dim), 3.0)
    history, lse = flash.attention(
        query, key, value, metadata=plan, attn_mask=None, softmax_scale=qk_dim**-0.5, return_softmax_lse=True, **attrs
    )
    expected = torch.zeros_like(history)
    expected[2:5] = 3.0
    expected_lse = torch.full((heads, 9), torch.inf, dtype=torch.float32, device=query.device)
    expected_lse[:, 2:5] = math.log(128)
    torch.testing.assert_close(history, expected)
    torch.testing.assert_close(lse, expected_lse, rtol=1e-5, atol=1e-5)
