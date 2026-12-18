# SPDX-License-Identifier: Apache-2.0

import sys
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from vllm_ascend.attention.gdn import (
    AscendGatedDeltaNetAttention,
    _fla_prefill_exports_checkpoints,
    _get_fla_gdn_prefill_op,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


@pytest.fixture(autouse=True)
def clear_prefill_probe():
    _get_fla_gdn_prefill_op.cache_clear()
    _fla_prefill_exports_checkpoints.cache_clear()
    yield
    _get_fla_gdn_prefill_op.cache_clear()
    _fla_prefill_exports_checkpoints.cache_clear()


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
    ("state_dtype", "has_intermediate", "supported"),
    [
        (torch.bfloat16, True, True),
        (torch.float32, True, False),
        (torch.float16, True, False),
        (torch.bfloat16, False, False),
    ],
)
def test_fla_checkpoint_requires_compatible_cache_and_operator(state_dtype, has_intermediate, supported):
    def with_h(*, return_intermediate_states=False):
        pass

    def without_h():
        pass

    kernel = with_h if has_intermediate else without_h
    assert _fla_prefill_exports_checkpoints(kernel, state_dtype) is supported
    assert _fla_prefill_exports_checkpoints(None, torch.bfloat16) is False


def test_chunk32_opaque_fla_keeps_ordinary_prefill():
    module = ModuleType("fla_npu.ops.ascendc")
    kernel = Mock()
    module.__dict__["chunk_gated_delta_rule_fwd"] = kernel
    with (
        patch.dict(sys.modules, {module.__name__: module}),
        patch(
            "vllm_ascend.attention.gdn.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A5),
        ),
        patch("vllm_ascend.attention.gdn.signature", side_effect=ValueError) as probe,
    ):
        assert _get_fla_gdn_prefill_op() is kernel
        for _ in range(2):
            assert not _fla_prefill_exports_checkpoints(kernel, torch.bfloat16)
        assert probe.call_count == 2  # One probe for beta, one for checkpoint support.


@pytest.mark.parametrize("device,expected", [(AscendDeviceType.A5, True), (AscendDeviceType.A3, False)])
def test_fp32_checkpoint_requires_chunk32_overlay(device, expected):
    def kernel(*, output_beta_eff=True, checkpoint_offsets=None, checkpoint_state=None):
        pass

    kernel.fp32_checkpoint_chunk_sizes = (32,)
    with patch("vllm_ascend.attention.gdn.get_current_hardware_profile", return_value=get_hardware_profile(device)):
        assert _fla_prefill_exports_checkpoints(partial(kernel, output_beta_eff=False), torch.float32) is expected


def test_fp32_checkpoint_uses_final_state_only_at_sequence_end():
    from vllm_ascend.ops import gdn_checkpoint

    metadata = SimpleNamespace(
        checkpoint=SimpleNamespace(checkpoint_offsets=torch.tensor([32, 48, 0])),
        prefill_query_start_loc=torch.tensor([0, 96, 144, 208]),
    )
    states = torch.tensor([1.25, 2.5, 3.75]).view(3, 1, 1, 1)
    with patch.object(gdn_checkpoint, "_write_gdn_checkpoint") as write:
        gdn_checkpoint.export_fla_fp32_checkpoint(None, metadata, None, states, states + 4)
    torch.testing.assert_close(write.call_args.args[3].flatten(), torch.tensor([1.25, 6.5, 3.75]))


def test_fp32_checkpoint_compacts_offsets_and_restores_rows():
    from vllm_ascend.device.device_op import A5DeviceAdaptor

    keep = torch.tensor([False, True, False, True])
    meta = SimpleNamespace(
        cu_seqlens_host=(0, 0, 64, 64, 160),
        cu_seqlens_kern=(0, 64, 160),
        keep_meta=keep,
        chunk_indices_chunk32_host=(0, 0, 0, 1, 1, 0, 1, 1, 1, 2),
    )
    initial = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1)
    workspace = torch.zeros_like(initial)
    q = torch.zeros(1, 160, 1, 1, dtype=torch.bfloat16)

    def fused(*args, initial_state, checkpoint_offsets, checkpoint_state, **kwargs):
        assert "return_intermediate_states" not in kwargs
        assert checkpoint_offsets.tolist() == [32, 64]
        torch.testing.assert_close(initial_state, initial[keep])
        checkpoint_state.copy_(initial_state + 0.0001)
        return q, initial_state + 10

    with patch(
        "vllm_ascend.device.device_op.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A5),
    ):
        _, final = A5DeviceAdaptor.fla_gdn_prefill(
            q,
            q,
            q,
            q,
            q,
            initial,
            1.0,
            meta,
            fused,
            checkpoint_offsets=torch.tensor([0, 32, 0, 64], dtype=torch.int32),
            checkpoint_state=workspace,
        )
    torch.testing.assert_close(workspace[keep], initial[keep] + 0.0001, rtol=0, atol=0)
    torch.testing.assert_close(final.flatten(), torch.tensor([0.0, 11.0, 2.0, 13.0]))
