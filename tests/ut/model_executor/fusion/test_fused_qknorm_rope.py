from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.model_executor.fusion import fused_qknorm_rope as fusion


class Rotary:
    def __init__(self, head_dim):
        self.head_size = head_dim
        self.rotary_dim = head_dim
        self.is_neox_style = True
        self.use_mtp = False
        self.cos_sin_cache = torch.empty(16, head_dim, dtype=torch.bfloat16)


class Norm:
    def __init__(self, head_dim):
        self.weight = torch.ones(head_dim, dtype=torch.bfloat16)
        self.bias = None
        self.bias_loaded = False
        self.variance_epsilon = 1e-6
        self.has_weight = True
        self.pass_weight = True
        self.variance_size_override = None


class AscendNorm(Norm):
    pass


class CustomNorm(Norm):
    pass


def _inputs(head_dim=128):
    q_size = 2 * head_dim
    kv_size = head_dim
    qkv = torch.empty(3, q_size + 2 * kv_size, dtype=torch.bfloat16)
    positions = torch.arange(3)
    return qkv, positions, AscendNorm(head_dim), AscendNorm(head_dim), Rotary(head_dim), q_size, kv_size


def _enable_fusion(monkeypatch):
    monkeypatch.setattr(fusion, "AscendRotaryEmbedding", Rotary)
    monkeypatch.setattr(fusion, "RMSNorm", Norm)
    monkeypatch.setattr(fusion, "AscendRMSNorm", AscendNorm)
    monkeypatch.setattr(fusion, "HAS_TRITON", True)
    monkeypatch.setattr(fusion, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False))
    monkeypatch.setattr(fusion, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    enabled = SimpleNamespace(fuse_qknorm_rope=True)
    monkeypatch.setattr(fusion, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=enabled))
    return enabled


def _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, head_dim):
    layer = SimpleNamespace(
        q_norm=q_norm, k_norm=k_norm, rotary_emb=rope, q_size=q_size, kv_size=kv_size, head_dim=head_dim
    )
    state = fusion.prepare_qknorm_rope_fusion(layer)
    if state is None:
        return None
    return fusion.maybe_fused_qknorm_rope(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, head_dim, state)


def test_prepare_skips_attention_without_qk_norm(monkeypatch):
    _enable_fusion(monkeypatch)

    assert fusion.prepare_qknorm_rope_fusion(SimpleNamespace(qk_norm=False)) is None


@pytest.mark.parametrize("has_config, sequence_parallel", [(False, False), (True, True), (True, False)])
def test_qwen3_mtp_requires_config_without_sequence_parallel(monkeypatch, has_config, sequence_parallel):
    _enable_fusion(monkeypatch)
    _, _, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    rope.use_mtp = True
    layer = SimpleNamespace(q_norm=q_norm, k_norm=k_norm, rotary_emb=rope, q_size=q_size, kv_size=kv_size, head_dim=128)
    config = object() if has_config else None
    monkeypatch.setattr(fusion, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(fusion, "enable_sp", lambda _: sequence_parallel)

    state = fusion.prepare_qknorm_rope_fusion(layer)

    assert (state is not None) == (has_config and not sequence_parallel)


def test_forward_uses_prepared_state_after_weights_change(monkeypatch):
    _enable_fusion(monkeypatch)
    kernel = Mock(return_value=(object(), object(), object()))
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    layer = SimpleNamespace(q_norm=q_norm, k_norm=k_norm, rotary_emb=rope, q_size=q_size, kv_size=kv_size, head_dim=128)
    assert not fusion.prepare_qknorm_rope_fusion(layer).use_bias

    q_norm.bias = torch.full_like(q_norm.weight, 0.25)
    k_norm.bias = torch.full_like(k_norm.weight, -0.5)
    q_norm.bias_loaded = k_norm.bias_loaded = True
    state = fusion.prepare_qknorm_rope_fusion(layer)
    static_checks = Mock(side_effect=AssertionError("Forward must use the prepared fusion state"))
    monkeypatch.setattr(fusion, "get_ascend_config", static_checks)

    for token_count in (1, 3):
        result = fusion.maybe_fused_qknorm_rope(
            qkv[:token_count], positions[:token_count], q_norm, k_norm, rope, q_size, kv_size, 128, state
        )
        assert result is kernel.return_value
        assert kernel.call_args.kwargs["q_bias"] is q_norm.bias
        assert kernel.call_args.kwargs["k_bias"] is k_norm.bias
    static_checks.assert_not_called()


def test_qwen3_qk_fusion_dispatch(monkeypatch):
    _enable_fusion(monkeypatch)
    fused = (object(), object(), object())
    kernel = Mock(return_value=fused)
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    q_norm.bias = torch.zeros(128, dtype=torch.bfloat16)
    k_norm.bias = torch.zeros(128, dtype=torch.bfloat16)

    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is fused
    assert kernel.call_args.kwargs["q_bias"] is None
    assert kernel.call_args.kwargs["k_bias"] is None


def test_qwen3_qk_fusion_passes_loaded_norm_biases(monkeypatch):
    _enable_fusion(monkeypatch)
    kernel = Mock(return_value=(object(), object(), object()))
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    q_norm.bias = torch.full((128,), 0.25, dtype=torch.bfloat16)
    k_norm.bias = torch.full((128,), -0.5, dtype=torch.bfloat16)
    q_norm.bias_loaded = k_norm.bias_loaded = True

    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is kernel.return_value
    assert kernel.call_args.kwargs["q_bias"] is q_norm.bias
    assert kernel.call_args.kwargs["k_bias"] is k_norm.bias


def test_qwen3_qk_fusion_falls_back_for_single_loaded_bias(monkeypatch):
    _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()

    for biased_norm in (q_norm, k_norm):
        biased_norm.bias = torch.full((128,), 0.25, dtype=torch.bfloat16)
        biased_norm.bias_loaded = True
        assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
        biased_norm.bias_loaded = False
    kernel.assert_not_called()


@pytest.mark.parametrize("reason", ["no_triton", "batch_invariant", "310p"])
def test_qwen3_qk_fusion_requires_supported_environment(monkeypatch, reason):
    _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    if reason == "no_triton":
        monkeypatch.setattr(fusion, "HAS_TRITON", False)
    elif reason == "batch_invariant":
        fusion.envs.VLLM_BATCH_INVARIANT = True
    else:
        monkeypatch.setattr(
            fusion, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType._310P)
        )

    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    kernel.assert_not_called()


@pytest.mark.parametrize(
    "reason",
    ["empty", "strided_qkv", "strided_positions", "strided_cache", "strided_weight", "strided_bias", "device"],
)
def test_qwen3_qk_fusion_requires_compatible_tensor_layout(monkeypatch, reason):
    _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    if reason == "empty":
        qkv, positions = qkv[:0], positions[:0]
    elif reason == "strided_qkv":
        qkv = qkv.T.contiguous().T
    elif reason == "strided_positions":
        positions = torch.arange(6)[::2]
    elif reason == "strided_cache":
        rope.cos_sin_cache = rope.cos_sin_cache.T.contiguous().T
    elif reason == "strided_weight":
        q_norm.weight = torch.ones(256, dtype=qkv.dtype)[::2]
    elif reason == "strided_bias":
        q_norm.bias = torch.ones(256, dtype=qkv.dtype)[::2]
        k_norm.bias = torch.ones_like(k_norm.weight)
        q_norm.bias_loaded = k_norm.bias_loaded = True
    else:
        positions = torch.empty_like(positions, device="meta")

    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    kernel.assert_not_called()


@pytest.mark.parametrize("reason", ["odd_rope_dim", "custom_norm"])
def test_qwen3_qk_fusion_rejects_incompatible_modules(monkeypatch, reason):
    _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    if reason == "odd_rope_dim":
        rope.rotary_dim = 127
        rope.cos_sin_cache = torch.empty(16, 127, dtype=qkv.dtype)
    else:
        q_norm = CustomNorm(128)

    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    kernel.assert_not_called()


def test_qwen3_qk_fusion_falls_back_for_incompatible_bias(monkeypatch):
    _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    q_norm.bias = torch.ones(128, dtype=torch.bfloat16)
    k_norm.bias = torch.ones(128, dtype=torch.float32)
    q_norm.bias_loaded = k_norm.bias_loaded = True

    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    kernel.assert_not_called()


def test_disabled_and_unsupported_inputs_fall_back(monkeypatch):
    enabled = _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()

    enabled.fuse_qknorm_rope = False
    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    enabled.fuse_qknorm_rope = True
    rope.is_neox_style = False
    assert _prepare_and_run(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    rope.is_neox_style = True
    assert _prepare_and_run(qkv.float(), positions, q_norm, k_norm, rope, q_size, kv_size, 128) is None
    kernel.assert_not_called()
