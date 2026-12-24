# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import torch
import torch_npu

from tests.ut.models.test_glm54_model import attention_update as cpu_attention_update
from tests.ut.models.test_glm54_model import config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.models.glm54 import config as config_module
from vllm_ascend.models.glm54.attention import _merge_banks


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3])
def test_int8_config_accepts_standard_devices(monkeypatch, device_type):
    monkeypatch.setattr(config_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    value = config()
    value.cache_config.cache_dtype = "int8"
    value.model_config.hf_config.kv_lora_rank = 512
    config_module.validate_glm54_config(value)
    value.model_config.hf_config.kv_lora_rank = 256
    with pytest.raises(ValueError, match="latent512/RoPE64"):
        config_module.validate_glm54_config(value)


@pytest.mark.parametrize("device_type", [AscendDeviceType.A5, AscendDeviceType._310P])
def test_int8_config_rejects_other_adaptors(monkeypatch, device_type):
    monkeypatch.setattr(config_module, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    value = config()
    value.cache_config.cache_dtype = "int8"
    with pytest.raises(ValueError, match="standard device adaptor"):
        config_module.validate_glm54_config(value)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_merge_matches_joint_softmax_with_extreme_scores(dtype, monkeypatch):
    monkeypatch.setattr(torch_npu, "npu_attention_update", cpu_attention_update, raising=False)
    torch.manual_seed(37)
    scores = torch.randn(3, 2, 17) * 30
    values = torch.randn(3, 17, 8)
    parts = []
    for selection in (slice(0, 5), slice(5, None)):
        logits = scores[..., selection]
        maximum = logits.amax(-1)
        mass = (logits - maximum.unsqueeze(-1)).exp().sum(-1)
        output = torch.einsum("thk,tkd->thd", logits.softmax(-1), values[:, selection]).to(dtype)
        parts.append((output, maximum.unsqueeze(0), mass.unsqueeze(0)))
    expected = torch.einsum("thk,tkd->thd", scores.softmax(-1), values).to(dtype)
    torch.testing.assert_close(
        _merge_banks(*parts, torch.tensor([scores.shape[0]])),
        expected,
        atol=0.008 if dtype == torch.bfloat16 else 1e-6,
        rtol=0.01,
    )


@pytest.mark.parametrize("empty", [(True, False), (False, True), (True, True)])
def test_merge_empty_banks_cannot_leak_nan(empty, monkeypatch):
    monkeypatch.setattr(torch_npu, "npu_attention_update", cpu_attention_update, raising=False)
    parts = []
    for missing in empty:
        parts.append(
            (
                torch.full((2, 3, 8), torch.nan if missing else 7.0),
                torch.full((1, 2, 3), -torch.inf if missing else 1000.0),
                torch.full((1, 2, 3), 0.0 if missing else 128.0),
            )
        )
    expected = torch.full((2, 3, 8), 0.0 if all(empty) else 7.0)
    torch.testing.assert_close(_merge_banks(*parts, torch.tensor([2])), expected, rtol=0, atol=0)


def test_float_config_does_not_require_hardware_probe(monkeypatch):
    probe = Mock(side_effect=AssertionError("unexpected hardware probe"))
    monkeypatch.setattr(config_module, "get_current_hardware_profile", probe)
    for dtype in ("auto", "bfloat16", "fp8"):
        value = config()
        value.cache_config.cache_dtype = dtype
        config_module.validate_glm54_config(value)
    probe.assert_not_called()
