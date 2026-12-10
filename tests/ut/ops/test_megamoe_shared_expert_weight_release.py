# SPDX-License-Identifier: Apache-2.0
"""Guards for releasing redundant shared-expert linear weights after MegaMoe fusion."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe import shared_experts as shared_experts_module
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
from vllm_ascend.quantization.quant_type import QuantType

_MODULE = shared_experts_module.__name__


def _make_mxfp8_linear(hidden: int = 8, out: int = 16) -> SimpleNamespace:
    weight_buf = torch.ones((hidden, out), dtype=torch.uint8)
    scale_buf = torch.ones((1, out, 2), dtype=torch.uint8)
    weight = torch.nn.Parameter(weight_buf, requires_grad=False)
    weight_scale = torch.nn.Parameter(scale_buf, requires_grad=False)
    return SimpleNamespace(
        weight=weight,
        weight_scale=weight_scale,
        _mxfp8_weight_buf=weight_buf,
        _mxfp8_scale_buf=scale_buf,
    )


def _make_runner(
    gate_up_proj: SimpleNamespace | None = None,
    down_proj: SimpleNamespace | None = None,
    *,
    multistream_overlap: bool = False,
) -> AscendSharedExperts:
    runner = object.__new__(AscendSharedExperts)
    runner.quant_type = QuantType.W8A8MXFP
    runner.multistream_overlap = multistream_overlap
    runner.megamoe_shared_weights_ready = True
    runner._megamoe_shared_fusion_disabled = False
    runner._megamoe_shared_weights_disposed = False
    runner._megamoe_shared_quant_type = QuantType.W8A8MXFP
    runner._megamoe_shared_weight_dtype = torch.float8_e4m3fn
    runner._megamoe_shared_fusion_platform = "A5/MXFP"
    runner._megamoe_shared_fusion = shared_experts_module.MegamoeSharedExpertFusion()
    gate_up = gate_up_proj or _make_mxfp8_linear(8, 16)
    down = down_proj or _make_mxfp8_linear(8, 8)
    runner.layer = SimpleNamespace(gate_up_proj=gate_up, down_proj=down)
    runner._megamoe_shared_parts = {
        "w1": torch.ones((16, 8), dtype=torch.uint8),
        "w2": torch.ones((8, 8), dtype=torch.uint8),
        "w1_scale": torch.ones((16, 1, 2), dtype=torch.uint8),
        "w2_scale": torch.ones((8, 1, 2), dtype=torch.uint8),
    }
    return runner


def _fake_vllm_config(*, runner_type: str | None = "generate") -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(runner_type=runner_type),
        weight_transfer_config=None,
    )


def test_publish_releases_redundant_mxfp8_shared_linear_weights() -> None:
    runner = _make_runner()
    cfg = _fake_vllm_config()
    with (
        patch(f"{_MODULE}.get_current_vllm_config", return_value=cfg),
        patch(f"{_MODULE}.use_cann_megamoe", return_value=True),
        patch(f"{_MODULE}.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A5)),
        patch(f"{_MODULE}.is_rl_weight_update_enabled", return_value=False),
        patch(f"{_MODULE}.moe_utils._get_cann_mega_moe_quant_settings", return_value=(0, 1, 2)),
        patch.object(torch.npu, "empty_cache") as empty_cache,
    ):
        runner._publish_megamoe_shared_fusion()

    assert runner._megamoe_shared_weights_disposed is True
    empty_cache.assert_called_once()
    for linear in (runner.layer.gate_up_proj, runner.layer.down_proj):
        assert linear.weight.numel() == 0
        assert linear.weight_scale.numel() == 0
        assert not hasattr(linear, "_mxfp8_weight_buf")
        assert not hasattr(linear, "_mxfp8_scale_buf")
    assert runner._megamoe_shared_parts["w1"].numel() == 16 * 8
    assert runner._megamoe_shared_parts["w2"].numel() == 8 * 8

    with pytest.raises(RuntimeError, match="process_weights_after_loading"):
        runner.forward(Mock(), Mock())


def test_release_protects_shared_storage_per_tensor() -> None:
    gate_up = _make_mxfp8_linear(8, 16)
    down = _make_mxfp8_linear(8, 8)
    runner = _make_runner(gate_up_proj=gate_up, down_proj=down)
    runner._megamoe_shared_parts["w1"] = gate_up.weight.data.view(-1)
    runner._megamoe_shared_parts["w2"] = down.weight.data.view(-1)
    cfg = _fake_vllm_config()

    with (
        patch(f"{_MODULE}.get_current_vllm_config", return_value=cfg),
        patch(f"{_MODULE}.use_cann_megamoe", return_value=True),
        patch(f"{_MODULE}.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A5)),
        patch(f"{_MODULE}.is_rl_weight_update_enabled", return_value=False),
        patch.object(torch.npu, "empty_cache") as empty_cache,
    ):
        runner._release_megamoe_redundant_shared_linear_weights()

    assert runner._megamoe_shared_weights_disposed is True
    empty_cache.assert_called_once()
    assert gate_up.weight.numel() == 8 * 16
    assert down.weight.numel() == 8 * 8
    assert hasattr(gate_up, "_mxfp8_weight_buf")
    assert hasattr(down, "_mxfp8_weight_buf")
    assert gate_up.weight_scale.numel() == 0
    assert down.weight_scale.numel() == 0
    assert not hasattr(gate_up, "_mxfp8_scale_buf")
    assert not hasattr(down, "_mxfp8_scale_buf")


@pytest.mark.parametrize(
    ("multistream_overlap", "use_megamoe", "device_type", "runner_type", "rl_enabled"),
    [
        pytest.param(True, True, AscendDeviceType.A5, "generate", False, id="multistream-overlap"),
        pytest.param(False, False, AscendDeviceType.A5, "generate", False, id="megamoe-inactive"),
        pytest.param(False, True, AscendDeviceType.A3, "generate", False, id="non-a5-a3"),
        pytest.param(False, True, AscendDeviceType._310P, "generate", False, id="non-a5-310p"),
        pytest.param(False, True, AscendDeviceType.A5, "draft", False, id="draft-runner"),
        pytest.param(False, True, AscendDeviceType.A5, None, False, id="unset-runner-type"),
        pytest.param(False, True, AscendDeviceType.A5, "pooling", False, id="pooling-runner"),
        pytest.param(False, True, AscendDeviceType.A5, "generate", True, id="rl-weight-update"),
    ],
)
def test_release_guards_keep_shared_linear_weights(
    multistream_overlap: bool,
    use_megamoe: bool,
    device_type: AscendDeviceType,
    runner_type: str | None,
    rl_enabled: bool,
) -> None:
    runner = _make_runner(multistream_overlap=multistream_overlap)
    cfg = _fake_vllm_config(runner_type=runner_type)

    with (
        patch(f"{_MODULE}.get_current_vllm_config", return_value=cfg),
        patch(f"{_MODULE}.use_cann_megamoe", return_value=use_megamoe),
        patch(f"{_MODULE}.get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
        patch(f"{_MODULE}.is_rl_weight_update_enabled", return_value=rl_enabled),
        patch.object(torch.npu, "empty_cache") as empty_cache,
    ):
        runner._release_megamoe_redundant_shared_linear_weights()

    assert runner._megamoe_shared_weights_disposed is False
    empty_cache.assert_not_called()
    assert runner.layer.gate_up_proj.weight.numel() == 8 * 16
    assert runner.layer.down_proj.weight.numel() == 8 * 8
