# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared inputs and helpers for the scale_and_add Triton op tests.

Both the PR two-card and the nightly single-card Triton entry points run the
same basic correctness check; the cases and the check helper live here so the
two suites stay in sync. Each suite keeps its own ``def test_*`` (the coverage
HTML generator walks ``ast.FunctionDef`` nodes, so the test functions must be
defined locally in each file, not re-exported by import).
"""

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.scale_and_add import scale_and_add_triton

# These kernels require Ascend A2/A3 (910B/C). Skip on other hardware, aligned
# with the upstream guard added in #18431.
REQUIRES_A2_A3 = pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="Requires Ascend A2/A3",
)

DEVICE = "npu"
# Tolerances stay tight at 1e-3 for all dtypes: scale_and_add is an elementwise
# op and the only source of numerical drift is dtype rounding of `x * scale`,
# which the original cases already verified at rtol=atol=1e-3.
RTOL = 1e-3
ATOL = 1e-3

# Shared basic correctness cases: shape / dtype / scale combinations that both
# the PR and nightly jobs exercise.
BASIC_CASES = [
    ((1, 2048), torch.float16, 1.25),
    ((4000, 2048), torch.float16, 0.75),
    ((4, 2048), torch.bfloat16, 1.0),
]


def _ref(x: torch.Tensor, y: torch.Tensor, scale: float) -> torch.Tensor:
    """PyTorch baseline for scale_and_add: output = x * scale + y (elementwise)."""
    return x * scale + y


def assert_scale_and_add_correct(shape, dtype, scale):
    """Run scale_and_add_triton on a random input of ``shape``/``dtype`` and
    assert it matches the PyTorch baseline ``x * scale + y``."""
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=dtype, device=DEVICE)
    y = torch.randn(*shape, dtype=dtype, device=DEVICE)

    out_triton = scale_and_add_triton(x, y, scale)
    out_ref = _ref(x, y, scale)

    assert out_triton.shape == out_ref.shape
    assert out_triton.dtype == out_ref.dtype
    assert torch.allclose(out_triton, out_ref, rtol=RTOL, atol=ATOL)
