# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for DFlash2 grouped convolution input validation and dispatch."""

from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ops.triton.spec_decode import dflash2_grouped_conv as mod


def test_empty_input_short_circuits():
    x = torch.empty(0, 1024, dtype=torch.bfloat16)
    out = mod.ascend_dflash2_grouped_conv_impl(x, x.new_empty(0, 2, 64), x.new_empty(2, 1024), 8, 16)
    assert out.shape == x.shape and out.dtype == x.dtype


def test_cpu_input_falls_back_to_upstream():
    x = torch.empty(8, 1024, dtype=torch.bfloat16)
    args = (x, x.new_empty(8, 2, 64), x.new_empty(2, 1024), 8, 16)
    with patch.object(mod, "upstream_grouped_conv", return_value=torch.empty_like(x)) as fallback:
        assert mod.ascend_dflash2_grouped_conv_impl(*args) is fallback.return_value
    fallback.assert_called_once_with(*args)


@pytest.mark.parametrize(
    "delta_shape,block_size,group_size,error",
    [
        ((8, 2), 8, 16, "Expected x"),
        ((7, 2, 64), 8, 16, "Inconsistent"),
        ((8, 2, 64), 0, 16, "positive"),
        ((8, 2, 64), 8, 0, "positive"),
    ],
)
def test_grouped_conv_rejects_invalid_inputs(delta_shape, block_size, group_size, error):
    with pytest.raises(ValueError, match=error):
        mod.ascend_dflash2_grouped_conv_impl(
            torch.empty(8, 1024), torch.empty(delta_shape), torch.empty(2, 1024), block_size, group_size
        )


def test_grouped_conv_fake_output():
    x = torch.empty(1024, 8, dtype=torch.bfloat16, device="meta").T
    delta = x.new_empty(8, 2, 2, 64)[:, 1]
    out = mod.ascend_dflash2_grouped_conv(x, delta, x.new_empty(2, 1024), 8, 16)
    assert out.shape == x.shape and out.dtype == x.dtype and out.device == x.device
    assert out.is_contiguous()
