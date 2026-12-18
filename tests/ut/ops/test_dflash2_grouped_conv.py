# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Ascend zero-gather DFlash2 grouped convolution dispatch."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv as mod


def test_can_use_ascend_kernel_guards() -> None:
    x = torch.empty((64, 2048), dtype=torch.bfloat16)
    delta = torch.empty((64, 2, 128), dtype=torch.bfloat16)
    base = torch.empty((2, 2048), dtype=torch.bfloat16)
    # CPU tensors must fall back.
    assert mod._can_use_ascend_kernel(x, delta, base, block_size=8, group_size=16) is False

    # Stub an NPU-like tensor descriptor to test shape/power-of-2 guards without NPU hardware.
    class _FakeNpuTensor:
        def __init__(self, shape, last_stride=1):
            self.shape = shape
            self.ndim = len(shape)
            self.device = SimpleNamespace(type="npu")
            self._last_stride = last_stride

        def stride(self, dim):
            return self._last_stride if dim == -1 else 1

    fx = _FakeNpuTensor((64, 2048))
    fd = _FakeNpuTensor((64, 2, 128))
    fb = _FakeNpuTensor((2, 2048))
    assert mod._can_use_ascend_kernel(fx, fd, fb, block_size=8, group_size=16) is True
    # Partial tail blocks (num_rows % block_size != 0) are supported via HAS_TAIL=True.
    assert (
        mod._can_use_ascend_kernel(_FakeNpuTensor((63, 2048)), _FakeNpuTensor((63, 2, 128)), fb, 8, 16)
        is True
    )
    assert mod._can_use_ascend_kernel(fx, fd, fb, block_size=7, group_size=16) is True
    # Mismatched ndim/shapes, taps != 2, block_size > 16, non-pow2 groups, oversized channels, or non-contiguous.
    assert mod._can_use_ascend_kernel(fx, _FakeNpuTensor((64, 128)), fb, block_size=8, group_size=16) is False
    assert mod._can_use_ascend_kernel(fx, _FakeNpuTensor((63, 2, 128)), fb, block_size=8, group_size=16) is False
    assert mod._can_use_ascend_kernel(fx, fd, _FakeNpuTensor((2, 1024)), block_size=8, group_size=16) is False
    assert mod._can_use_ascend_kernel(fx, fd, _FakeNpuTensor((3, 2048)), block_size=8, group_size=16) is False
    assert mod._can_use_ascend_kernel(fx, fd, fb, block_size=17, group_size=16) is False
    assert (
        mod._can_use_ascend_kernel(
            _FakeNpuTensor((64, 3072)), _FakeNpuTensor((64, 2, 192)), _FakeNpuTensor((2, 3072)), 8, 16
        )
        is False
    )
    assert (
        mod._can_use_ascend_kernel(
            _FakeNpuTensor((64, 8192)), _FakeNpuTensor((64, 2, 512)), _FakeNpuTensor((2, 8192)), 8, 16
        )
        is False
    )
    assert (
        mod._can_use_ascend_kernel(_FakeNpuTensor((64, 2048), last_stride=2), fd, fb, block_size=8, group_size=16)
        is False
    )


def test_empty_input_short_circuits() -> None:
    x = torch.empty((0, 2048), dtype=torch.bfloat16)
    delta = torch.empty((0, 2, 128), dtype=torch.bfloat16)
    base = torch.empty((2, 2048), dtype=torch.bfloat16)
    out = mod.ascend_dflash2_grouped_conv_impl(x, delta, base, block_size=8, group_size=16)
    assert out.shape == (0, 2048) and out.dtype == torch.bfloat16


def test_fallback_calls_upstream_when_ineligible() -> None:
    x = torch.randn((16, 2048), dtype=torch.bfloat16)
    delta = torch.randn((16, 2, 128), dtype=torch.bfloat16)
    base = torch.randn((2, 2048), dtype=torch.bfloat16)
    sentinel = torch.zeros_like(x)
    with patch("vllm.model_executor.models.qwen3_dflash2.dflash2_grouped_conv", return_value=sentinel) as mock_up:
        out = mod.ascend_dflash2_grouped_conv_impl(x, delta, base, block_size=8, group_size=16)
    mock_up.assert_called_once_with(x, delta, base, 8, 16)
    assert out is sentinel
