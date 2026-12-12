# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.sparse_flash_mla import sharedkv_flash_mla, sharedkv_flash_mla_metadata
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("explicit_indices", [False, True], ids=["causal", "dspark"])
def test_cann_sharedkv_swa_with_custom_ops_loaded(explicit_indices):
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("A2/A3 shared-KV path")
    assert enable_custom_op()
    num_heads, head_dim, page_size = 16, 512, 128
    query = torch.zeros((2, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
    kv = torch.ones((1, page_size, 1, head_dim), dtype=query.dtype, device=query.device)
    common = dict(
        cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32, device=query.device),
        seqused_kv=torch.tensor([2], dtype=torch.int32, device=query.device),
        cmp_ratio=1,
        ori_mask_mode=0 if explicit_indices else 4,
        cmp_mask_mode=3,
        ori_win_left=page_size - 1,
        ori_win_right=0,
        layout_q="TND",
    )
    meta_args, main_args = {}, {}
    if explicit_indices:
        indices = torch.full((2, 1, page_size), -1, dtype=torch.int32, device=query.device)
        indices[:, :, :2] = torch.arange(2, dtype=torch.int32, device=query.device)
        common["ori_topk_length"] = torch.full((2, 1), 2, dtype=torch.int32, device=query.device)
        meta_args["ori_topk"] = page_size
        main_args["ori_sparse_indices"] = indices
    plan = sharedkv_flash_mla_metadata(
        num_heads_q=num_heads,
        num_heads_kv=1,
        head_dim=head_dim,
        batch_size=1,
        max_seqlen_q=2,
        max_seqlen_kv=2,
        has_ori_kv=True,
        has_cmp_kv=False,
        **common,
        **meta_args,
    )
    output, _ = sharedkv_flash_mla(
        query,
        ori_kv=kv,
        ori_block_table=torch.zeros((1, 1), dtype=torch.int32, device=query.device),
        sinks=torch.zeros(num_heads, device=query.device),
        softmax_scale=head_dim**-0.5,
        metadata=plan,
        **common,
        **main_args,
    )
    # With zero scores and a zero sink, n visible unit values give n / (n + 1).
    expected = torch.full_like(query, 2 / 3)
    if not explicit_indices:
        expected[0].fill_(0.5)
    torch.testing.assert_close(output, expected)


def test_band_visible_lengths_require_one_row_per_query():
    if get_ascend_device_type() == AscendDeviceType.A5:
        pytest.skip("Continuous band visible-length replay requires the A2/A3 custom op")
    enable_custom_op()
    num_tokens, num_heads, head_dim, block_size = 2, 16, 512, 128
    band_mask_mode = 4
    query = torch.zeros((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
    kv = torch.ones((1, block_size, 1, head_dim), dtype=torch.bfloat16, device="npu")
    starts = torch.tensor([0, num_tokens], dtype=torch.int32, device="npu")
    lengths = torch.tensor([num_tokens], dtype=torch.int32, device="npu")
    visible = torch.ones((num_tokens, 1), dtype=torch.int32, device="npu")
    metadata = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
        num_heads,
        1,
        head_dim,
        cu_seqlens_q=starts,
        seqused_ori_kv=lengths,
        batch_size=1,
        max_seqlen_q=num_tokens,
        max_seqlen_ori_kv=num_tokens,
        ori_mask_mode=band_mask_mode,
        ori_win_left=block_size - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
        has_ori_kv=True,
        has_cmp_kv=False,
    )
    kwargs = dict(
        ori_kv=kv,
        ori_block_table=torch.tensor([[0]], dtype=torch.int32, device="npu"),
        cu_seqlens_q=starts,
        seqused_ori_kv=lengths,
        sinks=torch.zeros(num_heads, dtype=torch.float32, device="npu"),
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
        ori_mask_mode=band_mask_mode,
        ori_win_left=block_size - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    output, _ = torch.ops._C_ascend.npu_sparse_flash_mla(query, ori_topk_length=visible, **kwargs)
    torch.npu.synchronize()
    assert output.shape == query.shape
    assert torch.isfinite(output).all()
    # Zero queries give equal weight to each visible KV row and the zero
    # attention sink. A one-row replay window must yield 1 / (1 + 1), even
    # for the second query; ignoring visible lengths would yield 2 / 3 there.
    torch.testing.assert_close(output, torch.full_like(output, 0.5))

    with pytest.raises(RuntimeError, match="TND band ori_topk_length shape must be"):
        torch.ops._C_ascend.npu_sparse_flash_mla(query, ori_topk_length=visible[:1], **kwargs)
        torch.npu.synchronize()
