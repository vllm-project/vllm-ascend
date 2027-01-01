# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _get_fla_gdn_prefill_op,
    use_fla_checkpoint_prefill,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.fixture(autouse=True)
def clear_prefill_probe():
    _get_fla_gdn_prefill_op.cache_clear()
    yield
    _get_fla_gdn_prefill_op.cache_clear()


@pytest.mark.parametrize("device", list(AscendDeviceType))
@pytest.mark.parametrize("supports_beta_output", [False, True])
def test_fla_prefill_does_not_require_version(device, supports_beta_output):
    def extended(*, output_beta_eff=True):
        return output_beta_eff

    module = ModuleType("fla_npu.ops.ascendc")
    fla_op = extended if supports_beta_output else Mock()
    module.__dict__["chunk_gated_delta_rule_fwd"] = fla_op
    with (
        patch.dict(sys.modules, {module.__name__: module}),
        patch("vllm_ascend.attention.gdn.get_current_hardware_profile", return_value=get_hardware_profile(device)),
        patch("importlib.metadata.version", side_effect=AssertionError("FLA version must not be queried")),
    ):
        op = _get_fla_gdn_prefill_op()
        assert _get_fla_gdn_prefill_op() is op
    if supports_beta_output and device == AscendDeviceType.A5:
        assert op() is False
    else:
        assert op is fla_op


def test_missing_fla_entry_point_uses_fallback():
    with patch.dict(sys.modules, {"fla_npu.ops.ascendc": ModuleType("fla_npu.ops.ascendc")}):
        assert _get_fla_gdn_prefill_op() is None


@pytest.mark.parametrize("fused_available", [False, True])
def test_fla_supports_host_only_metadata(fused_available):
    module = ModuleType("fla_npu.ops.ascendc")
    module.__dict__["chunk_gated_delta_rule_fwd"] = Mock()
    with (
        patch.dict(sys.modules, {module.__name__: module}),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        patch("importlib.metadata.version", side_effect=AssertionError("FLA version must not be queried")),
        patch.object(AscendGatedDeltaNetAttention, "_probe_fused_chunk", return_value=fused_available),
    ):
        assert AscendGatedDeltaNetAttention._supports_host_metadata_prefill() is True


@pytest.mark.parametrize(
    "device,has_op,has_host_map,supported",
    [
        (AscendDeviceType.A2, True, True, True),
        (AscendDeviceType.A3, True, True, True),
        (AscendDeviceType.A5, True, True, True),
        (AscendDeviceType.A3, False, True, False),
        (AscendDeviceType.A5, True, False, False),
    ],
)
def test_fla_checkpoint_requires_operator_and_host_map(device, has_op, has_host_map, supported):
    class _HostMapCommon:
        mamba_prefill_checkpoints = None

    with (
        patch("vllm_ascend.attention.gdn.get_current_hardware_profile", return_value=get_hardware_profile(device)),
        patch(
            "vllm_ascend.attention.gdn.CommonAttentionMetadata",
            _HostMapCommon if has_host_map else SimpleNamespace,
        ),
        patch("vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=Mock() if has_op else None),
    ):
        assert use_fla_checkpoint_prefill() is supported
