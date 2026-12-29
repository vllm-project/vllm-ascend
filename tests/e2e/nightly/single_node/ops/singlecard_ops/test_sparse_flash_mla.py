# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.utils import enable_custom_op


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


@pytest.mark.parametrize("topk", [512, 1024])
def test_csa_valid_prefix_graph_replay(topk):
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("This test targets the arch22 CSA kernel")
    enable_custom_op()
    num_tokens, num_heads, head_dim, block_size = 2, 16, 512, 128
    ratio = 2
    ori_len = ratio * topk
    common = dict(
        cu_seqlens_q=torch.tensor([0, num_tokens], dtype=torch.int32, device="npu"),
        seqused_ori_kv=torch.tensor([ori_len], dtype=torch.int32, device="npu"),
        seqused_cmp_kv=torch.tensor([topk], dtype=torch.int32, device="npu"),
        cmp_residual_kv=torch.zeros(1, dtype=torch.int32, device="npu"),
        cmp_ratio=ratio,
        ori_mask_mode=4,
        cmp_mask_mode=3,
        ori_win_left=block_size - 1,
        ori_win_right=0,
        layout_q="TND",
        layout_kv="PA_BBND",
    )
    metadata = torch.ops._C_ascend.npu_sparse_flash_mla_metadata(
        num_heads,
        1,
        head_dim,
        batch_size=1,
        max_seqlen_q=num_tokens,
        max_seqlen_ori_kv=ori_len,
        max_seqlen_cmp_kv=topk,
        cmp_topk=topk,
        **common,
    )
    query = torch.zeros((num_tokens, num_heads, head_dim), dtype=torch.bfloat16, device="npu")
    cmp_kv = query.new_zeros((topk // block_size, block_size, 1, head_dim))
    cmp_kv[0, 0].fill_(1)
    cmp_kv[-1, -1].fill_(1)
    # With ratio 2 the two causal bounds are K-1 and K. Only row 1 sees the last key.
    full = torch.arange(topk, dtype=torch.int32, device="npu").repeat(num_tokens, 1, 1)
    full[0, 0, -1] = -1
    indices = full.clone()
    kwargs = dict(
        ori_kv=query.new_zeros((ori_len // block_size, block_size, 1, head_dim)),
        cmp_kv=cmp_kv,
        cmp_sparse_indices=indices,
        ori_block_table=torch.arange(ori_len // block_size, dtype=torch.int32, device="npu").view(1, -1),
        cmp_block_table=torch.arange(topk // block_size, dtype=torch.int32, device="npu").view(1, -1),
        sinks=torch.zeros(num_heads, dtype=torch.float32, device="npu"),
        metadata=metadata,
        softmax_scale=head_dim**-0.5,
        **common,
    )
    op = torch.ops._C_ascend.npu_sparse_flash_mla
    op(query, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output, _ = op(query, **kwargs)

    # Zero logits give the same weight to each visible KV and the one sink.
    window_and_sink = block_size + 1
    full_values = [1 / (window_and_sink + topk - 1), 2 / (window_and_sink + topk)]
    valid = topk // 2 + 1
    padded = full.clone()
    padded[:, :, valid:] = -1
    padded_values = [1 / (window_and_sink + valid)] * num_tokens
    for rows, values in ((full, full_values), (padded, padded_values), (full, full_values)):
        indices.copy_(rows)
        graph.replay()
        expected = torch.tensor(values, dtype=query.dtype).view(num_tokens, 1, 1)
        torch.testing.assert_close(output.cpu(), expected.expand(output.shape))
