# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ascend_forward_context import BF16_LINEAR_CHUNK_ROWS
from vllm_ascend.ops.linear import unquantized_gemm


@pytest.fixture
def chunked():
    token = BF16_LINEAR_CHUNK_ROWS.set(24)
    try:
        yield
    finally:
        BF16_LINEAR_CHUNK_ROWS.reset(token)


@pytest.mark.parametrize("rows", [6, 24, 30, 48, 90, 96])
@pytest.mark.parametrize("weight_format", [0, 2])
def test_chunking_preserves_rows_and_pads_only_the_last_gemm(chunked, rows, weight_format):
    x = torch.arange(rows, dtype=torch.bfloat16).view(rows, 1).expand(rows, 8)
    weight = torch.eye(8, dtype=x.dtype)
    with (
        patch("torch_npu.get_npu_format", return_value=weight_format, create=True),
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        result = unquantized_gemm(x, weight)

    assert torch.equal(result, x)
    parts = [call.args[0] for call in linear.call_args_list]
    assert len(parts) == (rows + 23) // 24
    assert all(part.shape == (min(rows, 24), 8) for part in parts)
    assert torch.count_nonzero(torch.cat(parts)[rows:]) == 0


@pytest.mark.parametrize("case", ["bias", "float", "3d", "transposed", "nz"])
def test_chunking_skips_unsupported_inputs(chunked, case):
    dtype = torch.float32 if case == "float" else torch.bfloat16
    x = torch.ones((36, 1, 8) if case == "3d" else (36, 8), dtype=dtype)
    weight = torch.ones(4, 8, dtype=dtype)
    if case == "transposed":
        weight = weight.T.contiguous().T
    bias = torch.ones(4, dtype=dtype) if case == "bias" else None
    with (
        patch("torch_npu.get_npu_format", return_value=29 if case == "nz" else 2, create=True),
        patch.object(F, "linear", wraps=F.linear) as linear,
    ):
        unquantized_gemm(x, weight, bias)
    linear.assert_called_once_with(x, weight, bias)


def test_default_gemm_never_queries_npu_format():
    x = torch.ones(96, 8, dtype=torch.bfloat16)
    weight = torch.eye(8, dtype=x.dtype)
    with patch("torch_npu.get_npu_format", create=True) as get_format:
        assert torch.equal(unquantized_gemm(x, weight), x)
    get_format.assert_not_called()
