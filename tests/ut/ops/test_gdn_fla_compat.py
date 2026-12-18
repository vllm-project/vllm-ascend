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


@pytest.mark.parametrize(
    ("device", "unit", "dtype", "spec", "exports", "expected"),
    [
        (AscendDeviceType.A5, 32, torch.bfloat16, None, True, 32),
        (AscendDeviceType.A5, 32, torch.float32, None, True, 64),
        (AscendDeviceType.A5, 32, torch.bfloat16, None, False, 64),
        (AscendDeviceType.A5, 32, torch.bfloat16, object(), True, 64),
        (AscendDeviceType.A5, 64, torch.bfloat16, None, True, 64),
        (AscendDeviceType.A5, None, torch.bfloat16, None, True, 64),
        (AscendDeviceType.A3, 32, torch.bfloat16, None, True, 64),
    ],
)
def test_checkpoint_alignment_requires_chunk32_export(device, unit, dtype, spec, exports, expected):
    from vllm_ascend.ops.gdn_checkpoint import _checkpoint_alignment

    config = SimpleNamespace(cache_config=SimpleNamespace(prefix_match_unit=unit), speculative_config=spec)
    layer = SimpleNamespace(vllm_config=config, get_state_dtype=lambda: (torch.bfloat16, dtype))

    def kernel(*, return_intermediate_states=False):
        pass

    with (
        patch("vllm_ascend.ops.gdn_checkpoint.get_current_hardware_profile", return_value=get_hardware_profile(device)),
        patch("vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=kernel if exports else None),
    ):
        assert _checkpoint_alignment(layer) == expected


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


@pytest.mark.parametrize("unit", [None, 32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("mode", ["enabled", "disabled", "missing_op", "mtp", "tp2", "no_apc"])
def test_workspace_reuse_independent_of_checkpoint_grid(monkeypatch, unit, dtype, mode):
    from vllm_ascend.ops import gdn_checkpoint as cp

    enabled = mode != "no_apc"
    cache = SimpleNamespace(
        enable_prefix_caching=enabled, mamba_cache_mode="align" if enabled else "none", prefix_match_unit=unit
    )
    config = SimpleNamespace(
        cache_config=cache,
        speculative_config=SimpleNamespace(use_eagle_block_drop=lambda: False) if mode == "mtp" else None,
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, tensor_parallel_size=2 if mode == "tp2" else 1, use_ubatching=False
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
    )
    layer = SimpleNamespace(
        vllm_config=config,
        head_k_dim=128,
        head_v_dim=128,
        num_k_heads=16,
        num_v_heads=32,
        conv_kernel_size=4,
        register_buffer=Mock(),
        get_state_dtype=lambda: (torch.bfloat16, dtype),
    )

    def kernel(*, return_intermediate_states=False, checkpoint_offsets=None, checkpoint_state=None):
        pass

    kernel.fp32_checkpoint_chunk_sizes = (32,)
    profile = get_hardware_profile(AscendDeviceType.A5)
    monkeypatch.setenv("VLLM_ASCEND_GDN_PREFILL_REUSE", "0" if mode == "disabled" else "1")
    with (
        patch.object(cp, "get_ascend_config", return_value=SimpleNamespace(gdn_internal_prefill_checkpoints=True)),
        patch.object(cp, "get_current_hardware_profile", return_value=profile),
        patch("vllm_ascend.attention.gdn.get_current_hardware_profile", return_value=profile),
        patch(
            "vllm_ascend.attention.gdn._get_fla_gdn_prefill_op", return_value=None if mode == "missing_op" else kernel
        ),
    ):
        cp.initialize_gdn_checkpoints(layer)

    assert getattr(layer, "_reuse_gdn_prefill", False) is (mode == "enabled")
    if enabled:
        narrow = unit == 32 and mode not in ("missing_op", "mtp")
        assert layer._checkpoint_alignment == (32 if narrow else 64)
    else:
        assert not hasattr(layer, "_checkpoint_alignment")
