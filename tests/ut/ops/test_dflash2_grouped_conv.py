# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Ascend zero-gather DFlash2 grouped convolution dispatch."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv as mod


def test_can_use_ascend_kernel_guards() -> None:
    # Shape validation and inner-stride normalization happen before the fast-path guard.
    def fake(*shape, dtype=torch.bfloat16):
        return SimpleNamespace(shape=shape, device=SimpleNamespace(type="npu"), dtype=dtype)

    def eligible(rows=64, hidden=2048, width=8, group=16, taps=2, dtype=torch.bfloat16):
        return mod._can_use_ascend_kernel(
            fake(rows, hidden, dtype=dtype),
            fake(rows, taps, hidden // group, dtype=dtype),
            fake(taps, hidden, dtype=dtype),
            width,
            group,
        )

    assert eligible()
    assert eligible(rows=63)
    assert eligible(width=7, dtype=torch.float16)
    assert eligible(hidden=3072)
    assert eligible(hidden=5120, width=32)
    assert not eligible(taps=3)
    assert not eligible(hidden=512)
    assert not eligible(width=17)
    assert not eligible(hidden=1536)
    assert not eligible(hidden=3072, group=12)
    assert not eligible(dtype=torch.float32)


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
    with patch.object(mod, "upstream_grouped_conv", return_value=sentinel) as mock_up:
        out = mod.ascend_dflash2_grouped_conv_impl(x, delta, base, block_size=8, group_size=16)
    mock_up.assert_called_once_with(x, delta, base, 8, 16)
    assert out is sentinel


@pytest.mark.parametrize(
    "delta_shape,base_hidden,block_size,group_size",
    [
        ((8, 2), 1024, 8, 16),
        ((7, 2, 64), 1024, 8, 16),
        ((8, 2, 64), 512, 8, 16),
        ((8, 3, 64), 1024, 8, 16),
        ((8, 2, 64), 1024, 0, 16),
        ((8, 2, 64), 1024, 8, 0),
        ((8, 2, 64), 1024, 8, 15),
    ],
)
def test_grouped_conv_rejects_invalid_inputs(delta_shape, base_hidden, block_size, group_size):
    with pytest.raises(ValueError, match="Expected|Inconsistent"):
        mod.ascend_dflash2_grouped_conv_impl(
            torch.empty(8, 1024), torch.empty(delta_shape), torch.empty(2, base_hidden), block_size, group_size
        )


def test_grouped_conv_fake_output():
    x = torch.empty(1024, 8, dtype=torch.bfloat16, device="meta").T
    delta = x.new_empty(8, 2, 2, 64)[:, 1]
    out = mod.ascend_dflash2_grouped_conv(x, delta, x.new_empty(2, 1024), 8, 16)
    assert out.shape == x.shape and out.dtype == x.dtype and out.device == x.device
    assert out.is_contiguous()
