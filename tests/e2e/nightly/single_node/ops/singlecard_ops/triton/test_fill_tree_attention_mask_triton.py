# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.spec_decode.tree.input_prep import fill_tree_attention_mask_triton


@pytest.mark.parametrize(
    ("width", "budget", "causal", "kv_len", "dtype"),
    [
        (1, 4, False, 128, torch.bool),
        (3, 4, False, 256, torch.int8),
        (5, 4, False, 256, torch.int8),
        (67, 66, False, 203, torch.bool),
        (67, 4, True, 256, torch.int8),
    ],
)
def test_mask_with_prefix_and_truncated_siblings(width, budget, causal, kv_len, dtype):
    visibility = torch.eye(budget, dtype=torch.bool)
    visibility[2:, 0] = True
    # Cross both a Q tile and a KV tile, with a different prefix per request.
    roots = torch.tensor([2, 127], dtype=torch.int32)
    mask = torch.empty((2, 1, width, kv_len), dtype=dtype, device="npu")
    parents = torch.zeros((2, budget), dtype=torch.int32)
    parents[:, 2:] = 1
    fill_tree_attention_mask_triton(mask, parents.npu(), roots.npu(), causal=causal)
    expected = torch.ones_like(mask, device="cpu")
    for row, root in enumerate(roots.tolist()):
        if causal:
            expected[row, 0] = torch.arange(kv_len) > root + torch.arange(width)[:, None]
        else:
            expected[row, 0, :, : root + 1] = 0
            expected[row, 0, 1:, root + 1 : root + width] = ~visibility[: width - 1, : width - 1]
    torch.testing.assert_close(mask.cpu(), expected)
