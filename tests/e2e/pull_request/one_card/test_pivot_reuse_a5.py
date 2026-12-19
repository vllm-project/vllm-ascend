# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("rows,context", [(1, 8192), (4, 4096), (4, 8192), (5, 8192), (8, 65536), (17, 16384)])
def test_pivot_reuse_support_and_causal_suffix(rows, context):
    """Give each query group a distinct, separated Top-2048 set with no cutoff ties."""
    assert enable_custom_op()
    query = torch.zeros(rows, 32, 128, dtype=torch.bfloat16)
    key = torch.zeros(context, 128, dtype=query.dtype)
    generator = torch.Generator().manual_seed(42)
    # Before 4096 visible tokens the kernel selects each row independently.
    width = 1 if context == 4096 else 4
    groups = []
    for channel, start in enumerate(range(0, rows, width)):
        query[start : start + width, :, channel] = 1
        ids = torch.randperm(context - rows, generator=generator)[:2048]
        key[ids, channel] = 2
        groups.append((start, set(ids.tolist())))

    indices, _ = torch.ops._C_ascend.npu_pivot_lightning_indexer(
        query=query.npu(),
        key=key.view(-1, 128, 1, 128).npu(),
        weights=torch.ones(rows, 32, device="npu", dtype=query.dtype),
        actual_seq_lengths_query=torch.tensor([rows], device="npu", dtype=torch.int32),
        actual_seq_lengths_key=torch.tensor([context], device="npu", dtype=torch.int32),
        block_table=torch.arange(context // 128, device="npu", dtype=torch.int32)[None],
        layout_query="TND",
        layout_key="PA_BSND",
        sparse_count=2048,
        sparse_mode=3,
    )
    assert indices.shape == (rows, 1, 2048)
    output = indices.cpu()[:, 0].tolist()
    for start, expected in groups:
        assert set(output[start]) == expected
        first_new = context - rows + start + 1
        for offset in range(1, min(width, rows - start)):
            assert output[start + offset] == output[start][:-offset] + list(range(first_new, first_new + offset))
