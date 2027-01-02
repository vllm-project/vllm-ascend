# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Nightly single-card entry point for the scale_and_add Triton op.

The three basic correctness cases are shared with the PR two-card job via
``scale_and_add_test_utils``; this file defines the local ``def test_*`` wrapper
(the coverage HTML generator walks ``ast.FunctionDef`` nodes, so the test must
be defined here, not re-exported). This file adds the nightly-only FP32 case
and the boundary / guard-row coverage.
"""

import pytest
import torch

from vllm_ascend.ops.triton.scale_and_add import scale_and_add_triton
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

from .scale_and_add_test_utils import (
    ATOL,
    BASIC_CASES,
    DEVICE,
    REQUIRES_A2_A3,
    RTOL,
    _ref,
    assert_scale_and_add_correct,
)

_REQUIRES_A2_A3 = REQUIRES_A2_A3


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


# ---------------------------------------------------------------------------
# Shared basic correctness cases (also run in the PR two-card lane).
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(("shape", "dtype", "scale"), BASIC_CASES)
@torch.inference_mode()
def test_scale_and_add_triton_correctness(shape, dtype, scale):
    """compare the correctness of scale_and_add_triton with the PyTorch baseline."""
    assert_scale_and_add_correct(shape, dtype, scale)


# ---------------------------------------------------------------------------
# Nightly-only correctness case: an FP32 / larger-hidden shape not in the
# shared PR set.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("shape", "dtype", "scale"),
    [((8, 4096), torch.float32, 0.5)],
)
@torch.inference_mode()
def test_scale_and_add_triton_correctness_fp32(shape, dtype, scale):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=DEVICE)
    y = torch.randn(*shape, dtype=dtype, device=DEVICE)

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == out_ref.shape
    assert out_triton.dtype == out_ref.dtype
    assert torch.allclose(out_triton, out_ref, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Boundary: different rank shapes (1D, 3D). The kernel only relies on
# x.numel() and x.shape[-1], so multi-rank tensors must work too.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        pytest.param((2048,), torch.float16, id="1d-fp16"),
        pytest.param((2, 4, 1024), torch.float32, id="3d-fp32"),
        pytest.param((1, 1, 4096), torch.float32, id="3d-single-row-fp32"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_various_ranks(shape, dtype):
    torch.manual_seed(1)
    x = torch.randn(*shape, dtype=dtype, device=DEVICE)
    y = torch.randn(*shape, dtype=dtype, device=DEVICE)
    scale = 0.875

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == out_ref.shape
    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# Boundary: scale edge values (0, negative, large). scale=0 must degenerate
# to `0 + y == y` exactly; negative / large exercise the multiply path.
# fp32 is used so the comparison isolates kernel logic from low-precision
# rounding (the kernel and eager may round bf16 intermediates differently).
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(0.0, id="scale-zero"),
        pytest.param(-1.5, id="scale-negative"),
        pytest.param(1e4, id="scale-large"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_scale_boundary(scale):
    torch.manual_seed(2)
    shape = (2, 2048)
    dtype = torch.float32
    x = torch.randn(*shape, dtype=dtype, device=DEVICE)
    y = torch.randn(*shape, dtype=dtype, device=DEVICE)

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# Boundary: tiny / non-power-of-two sizes exercise the `offsets < n_elements`
# tail mask path of the kernel.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    "n",
    [
        pytest.param(1, id="size-1"),
        pytest.param(7, id="size-7-non-pow2"),
        pytest.param(1025, id="size-1025-tail"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_tail_mask(n):
    # fp32 so the comparison isolates the tail-mask logic from low-precision
    # rounding (bf16/fp16 intermediates round differently in the kernel vs
    # eager, which can exceed rtol=1e-3 even when the logic is correct).
    dtype = torch.float32
    torch.manual_seed(3)
    x = torch.randn(n, dtype=dtype, device=DEVICE)
    y = torch.randn(n, dtype=dtype, device=DEVICE)
    scale = 1.5

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == (n,)
    torch.testing.assert_close(
        out_triton.float().cpu(),
        out_ref.float().cpu(),
        rtol=RTOL,
        atol=ATOL,
    )


# ---------------------------------------------------------------------------
# Boundary: non-contiguous input. The kernel reads inputs via linear pointer
# offsets and ignores strides, so a non-contiguous tensor would silently
# compute on the wrong elements. The entry point now guards this with an
# explicit `is_contiguous()` raise. Exercise each operand independently so
# removing either guard still turns the test red.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@pytest.mark.parametrize(
    ("strided_operand", "match"),
    [
        pytest.param("x", "x must be contiguous", id="strided-x"),
        pytest.param("y", "y must be contiguous", id="strided-y"),
    ],
)
@torch.inference_mode()
def test_scale_and_add_triton_non_contiguous_raises(strided_operand, match):
    # Build a non-contiguous tensor that keeps the same shape as a contiguous
    # one, so the contiguity guard (not the shape guard) is what fires.
    # `as_strided` with a doubled row stride is non-contiguous by construction
    # and is robust to backend-specific view behavior (e.g. flip may return a
    # contiguous copy on NPU).
    shape = (4, 2048)
    rows, cols = shape

    def _non_contiguous():
        big = torch.randn(rows, cols * 2, dtype=torch.float32, device=DEVICE)
        return big.as_strided(shape, (cols * 2, 1))

    def _contiguous():
        return torch.randn(*shape, dtype=torch.float32, device=DEVICE)

    x = _non_contiguous() if strided_operand == "x" else _contiguous()
    y = _non_contiguous() if strided_operand == "y" else _contiguous()
    assert x.shape == y.shape == shape
    assert (not x.is_contiguous()) if strided_operand == "x" else x.is_contiguous()

    with pytest.raises(ValueError, match=match):
        scale_and_add_triton(x, y, 1.0)


# ---------------------------------------------------------------------------
# Negative: mismatched shapes must hit the shape-equality `raise ValueError` guard.
# ---------------------------------------------------------------------------
@_REQUIRES_A2_A3
@torch.inference_mode()
def test_scale_and_add_triton_shape_mismatch_raises():
    x = torch.randn(2, 2048, dtype=torch.float16, device=DEVICE)
    y = torch.randn(3, 2048, dtype=torch.float16, device=DEVICE)

    with pytest.raises(ValueError, match="same shape"):
        scale_and_add_triton(x, y, 1.0)
