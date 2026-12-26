# SPDX-License-Identifier: Apache-2.0
"""NPU unit tests for the narrow Ascend unquantized_gemm shape-invariance
workaround (K >= 4096 and 8 < M <= 64 only).

Requires an Ascend NPU device; skipped on CPU hosts where the CANN GEMM kernel
is not exercised.

Coverage boundary: the workaround intentionally only covers the prefill window
K >= 4096 and 8 < M <= 64. Shapes with M > 64 (e.g. 96->128, 100->128) and
decode shapes M <= 8 keep the original single-GEMM path.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops.linear import unquantized_gemm

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU required to exercise CANN GEMM shape invariance",
)


def _inputs(m_pad, k, n, dtype, seed=42):
    torch.manual_seed(seed)
    x = torch.randn(m_pad, k, dtype=dtype, device="npu:0")
    w = torch.randn(n, k, dtype=dtype, device="npu:0")
    return x, w


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_m60_m64_prefix_is_bit_identical(dtype):
    x, w = _inputs(64, 4096, 2048, dtype)
    y60 = unquantized_gemm(x[:60].contiguous(), w, None)
    y64 = unquantized_gemm(x, w, None)[:60]
    assert torch.equal(y60, y64)


@pytest.mark.parametrize(
    "m_small,m_pad,k,n",
    [
        (15, 64, 4096, 2048),
        (31, 64, 4096, 2048),
        (60, 64, 4096, 2048),
        (61, 64, 4096, 2048),
        (62, 64, 4096, 2048),
        (63, 64, 4096, 2048),
        (60, 64, 8192, 2048),
    ],
)
def test_covered_boundary_cases_are_invariant(m_small, m_pad, k, n):
    x, w = _inputs(m_pad, k, n, torch.bfloat16)
    y_small = unquantized_gemm(x[:m_small].contiguous(), w, None)
    y_pad = unquantized_gemm(x, w, None)[:m_small]
    assert torch.equal(y_small, y_pad)


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_decode_bypass_matches_plain_linear(m):
    """M <= 8 keeps the original kernel path and numerics."""
    x, w = _inputs(m, 4096, 2048, torch.bfloat16)
    assert torch.equal(unquantized_gemm(x, w, None), F.linear(x, w, None))


@pytest.mark.parametrize("m,k", [(60, 2048), (100, 4096), (256, 4096)])
def test_uncovered_shapes_keep_original_path(m, k):
    """K < 4096 or M > 64 bypass the workaround unchanged."""
    x, w = _inputs(m, k, 2048, torch.bfloat16)
    assert torch.equal(unquantized_gemm(x, w, None), F.linear(x, w, None))


@pytest.mark.parametrize("m", [1, 9, 32, 33, 60, 64, 100])
def test_output_shape_and_dtype(m):
    x, w = _inputs(m, 4096, 2048, torch.bfloat16)
    y = unquantized_gemm(x, w, None)
    assert y.shape == (m, 2048)
    assert y.dtype == x.dtype
