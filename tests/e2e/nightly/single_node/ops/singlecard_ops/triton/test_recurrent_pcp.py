# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask, pcp_scatter


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows,width", [(1, 2560), (7, 10240), (4096, 10240), (0, 2560)])
@pytest.mark.parametrize("op", [pcp_index_mask, pcp_scatter])
def test_pcp_index_mask_matches_reference(dtype, rows, width, op):
    value = torch.randn(rows, width, device="npu", dtype=dtype)
    indices = torch.arange(rows - 1, -1, -1, device="npu", dtype=torch.long)
    valid = torch.ones(rows, device="npu", dtype=torch.bool)
    if rows > 1:
        valid[-1] = False
        indices[-1] = 2**30
        # Invalid rows must not load this out-of-range address.
    expected = value[indices.masked_fill(~valid, 0)].masked_fill(~valid[:, None], 0)
    actual = op(value, indices, valid)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("op", [pcp_index_mask, pcp_scatter])
def test_pcp_index_mask_empty_source_zero_padding(op):
    value = torch.empty(0, 10240, device="npu", dtype=torch.bfloat16)
    indices = torch.zeros(3, device="npu", dtype=torch.long)
    valid = torch.zeros(3, device="npu", dtype=torch.bool)
    actual = op(value, indices, valid)
    torch.testing.assert_close(actual, torch.zeros(3, 10240, device="npu", dtype=value.dtype), rtol=0, atol=0)
