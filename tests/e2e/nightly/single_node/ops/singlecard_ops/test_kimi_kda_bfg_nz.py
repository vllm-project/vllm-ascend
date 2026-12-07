# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_ascend import utils
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


@pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.KDA_BF16_BFG_NZ_PADDING),
    reason="Requires aligned BF16 B/F/G NZ projection support",
)
def test_kimi_kda_bfg_nz_matches_nd(monkeypatch):
    torch.npu.set_device(0)
    from vllm_ascend.ops.kimi_kda import _KDAAlignedBFGLinearMethod

    monkeypatch.setattr(utils, "get_ascend_config", lambda: SimpleNamespace(weight_nz_mode=2))
    layer = nn.Module()
    layer.prefix = "model.layers.0.self_attn.in_proj_gfab"
    weight = torch.randn(1542, 7168, device="npu", dtype=torch.bfloat16) * (7168**-0.5)
    x = torch.randn(48, 7168, device="npu", dtype=torch.bfloat16)
    expected = nn.functional.linear(x, weight)
    layer.weight = nn.Parameter(weight, requires_grad=False)
    method = _KDAAlignedBFGLinearMethod()
    method.process_weights_after_loading(layer)

    assert layer.weight.shape == (1552, 7168)
    assert utils.is_internal_npu_format(layer.weight)
    actual = method.apply(layer, x)
    assert actual.shape == (48, 1542)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
