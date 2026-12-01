# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend import ascend_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner


@pytest.fixture
def a5_config(monkeypatch):
    monkeypatch.setattr(ascend_config, "_MEGA_MOE_SUPPORTED", None)
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    return lambda **kwargs: ascend_config.AscendConfig(
        sparse_kv_offload_config=SimpleNamespace(enabled=False), **kwargs
    )


@pytest.mark.parametrize("selection", [True, "true"])
def test_rc_deepgemm_defaults_to_mode_three_without_cann(a5_config, monkeypatch, selection):
    monkeypatch.setattr(ascend_config.importlib.util, "find_spec", lambda _: None)
    config = a5_config(deepgemm_mega_moe=selection)
    assert config.deepgemm_mega_moe
    assert config.enable_fused_mc2 == 1
    assert not ascend_config.is_mega_moe_supported()


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_rc_deepgemm_rejects_incompatible_explicit_mode(a5_config, mode):
    with pytest.raises(ValueError, match="requires enable_fused_mc2=3"):
        a5_config(deepgemm_mega_moe=True, enable_fused_mc2=mode)


def test_rc_deepgemm_rejects_unsupported_hardware(a5_config, monkeypatch):
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    with pytest.raises(ValueError, match="requires Ascend 950"):
        a5_config(deepgemm_mega_moe=True)


@pytest.mark.parametrize("shared", [False, True])
def test_rc_runner_consumes_fused_output_without_second_shared_call_or_scale(shared):
    runner = AscendMoERunner.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    runner.moe_config = SimpleNamespace(deepgemm_mega_moe=True)
    runner._deepgemm_mega_moe = True
    runner.gate = None
    runner._sequence_parallel_context = nullcontext
    output = torch.full((2, 4), 3.0)
    runner.routed_experts = SimpleNamespace(forward_impl=Mock(return_value=(output, object()) if shared else output))
    runner.ascend_shared_experts = Mock() if shared else None
    result = runner._forward_impl(torch.ones_like(output), torch.ones(2, 8), None)
    if shared:
        assert result == (None, output)
        assert runner.ascend_shared_experts is not None
        runner.ascend_shared_experts.assert_not_called()
        runner.ascend_shared_experts.forward.assert_not_called()
    else:
        assert result is output
    runner.routed_scaling_factor = 1.5
    shared_result, routed_result = runner._maybe_apply_routed_scale_to_output(None, output)
    assert shared_result is None and routed_result is output
