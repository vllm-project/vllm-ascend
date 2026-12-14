# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from unittest.mock import MagicMock

import pytest
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.dequant_swiglu_quant import shared_dequant_swiglu_quant


@pytest.mark.parametrize("num_tokens", [0, 1, 8, 64])
@pytest.mark.parametrize("width", [256, 4096, 6144])
@pytest.mark.parametrize("weight_scale_column", [False, True])
@pytest.mark.parametrize("limit,use_gate_up_mode", [(0.0, True), (10.0, True), (0.0, False), (10.0, False)])
def test_shared_dequant_swiglu_public_dispatch(
    monkeypatch, num_tokens, width, weight_scale_column, limit, use_gate_up_mode
):
    x = torch.arange(num_tokens * width, dtype=torch.int32).reshape(num_tokens, width)
    weight_scale = torch.arange(width, dtype=torch.float32) + 1
    if weight_scale_column:
        weight_scale = weight_scale.unsqueeze(1)
    activation_scale = torch.ones(num_tokens)
    output = torch.ones((num_tokens, width // 2), dtype=torch.int8)
    scale = torch.ones(num_tokens, dtype=torch.float32)
    operator = MagicMock(return_value=(output, scale))
    monkeypatch.setattr(torch_npu, "npu_dequant_swiglu_quant", operator, raising=False)

    actual, actual_scale = shared_dequant_swiglu_quant(
        x,
        weight_scale,
        activation_scale,
        limit,
        use_gate_up_mode=use_gate_up_mode,
        glu_alpha=1.702,
        glu_bias=1.0,
    )

    assert actual.shape == (num_tokens, width // 2)
    assert actual_scale.shape == (num_tokens,)
    assert actual.dtype == torch.int8
    assert actual_scale.dtype == torch.float32
    if num_tokens == 0:
        operator.assert_not_called()
        return

    operator.assert_called_once()
    kwargs = operator.call_args.kwargs
    assert kwargs["x"] is x
    assert kwargs["weight_scale"].shape == (width,)
    assert kwargs["weight_scale"].data_ptr() == weight_scale.data_ptr()
    assert kwargs["activation_scale"] is activation_scale
    assert kwargs["group_index"] is None
    assert kwargs["activate_left"] is True
    assert kwargs["quant_mode"] == 1
    assert kwargs["swiglu_mode"] == (2 if use_gate_up_mode else 1)
    assert kwargs["clamp_limit"] == (torch.finfo(torch.float32).max if use_gate_up_mode and limit == 0 else limit)
    assert kwargs["glu_alpha"] == 1.702
    assert kwargs["glu_bias"] == 1.0
    assert actual is output and actual_scale is scale
