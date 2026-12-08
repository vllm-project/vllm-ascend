from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.common.ops import fused_qknorm_rope as fusion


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
    enabled = SimpleNamespace(fuse_qknorm_rope=True)
    monkeypatch.setattr(fusion, "get_ascend_config", lambda: SimpleNamespace(ascend_compilation_config=enabled))
    return enabled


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


def test_forward_uses_prepared_bias_state(monkeypatch):
    _enable_fusion(monkeypatch)
    kernel = Mock(return_value=(object(), object(), object()))
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    layer = SimpleNamespace(q_norm=q_norm, k_norm=k_norm, rotary_emb=rope, q_size=q_size, kv_size=kv_size, head_dim=128)
    q_norm.bias = torch.full_like(q_norm.weight, 0.25)
    k_norm.bias = torch.full_like(k_norm.weight, -0.5)
    unloaded = fusion.prepare_qknorm_rope_fusion(layer)
    q_norm.bias_loaded = k_norm.bias_loaded = True
    loaded = fusion.prepare_qknorm_rope_fusion(layer)
    assert unloaded is not None and loaded is not None

    static_checks = Mock(side_effect=AssertionError("Forward must use the prepared fusion state"))
    monkeypatch.setattr(fusion, "get_ascend_config", static_checks)
    for state, q_bias, k_bias in [(unloaded, None, None), (loaded, q_norm.bias, k_norm.bias)]:
        result = fusion.maybe_fused_qknorm_rope(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128, state)
        assert result is kernel.return_value
        assert kernel.call_args.kwargs["q_bias"] is q_bias
        assert kernel.call_args.kwargs["k_bias"] is k_bias
    static_checks.assert_not_called()


@pytest.mark.parametrize("k_dtype", [None, torch.float32], ids=["single_loaded_bias", "incompatible_bias"])
def test_prepare_rejects_unsupported_biases(monkeypatch, k_dtype):
    _enable_fusion(monkeypatch)
    _, _, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    q_norm.bias = torch.ones_like(q_norm.weight)
    q_norm.bias_loaded = True
    if k_dtype is not None:
        k_norm.bias = torch.ones_like(k_norm.weight, dtype=k_dtype)
        k_norm.bias_loaded = True

    layer = SimpleNamespace(q_norm=q_norm, k_norm=k_norm, rotary_emb=rope, q_size=q_size, kv_size=kv_size, head_dim=128)
    assert fusion.prepare_qknorm_rope_fusion(layer) is None


@pytest.mark.parametrize("reason", ["empty", "strided", "fp32"])
def test_forward_rejects_unsupported_qkv(monkeypatch, reason):
    _enable_fusion(monkeypatch)
    kernel = Mock()
    monkeypatch.setattr(fusion.DeviceOperator, "split_qkv_rmsnorm_rope", kernel)
    qkv, positions, q_norm, k_norm, rope, q_size, kv_size = _inputs()
    layer = SimpleNamespace(q_norm=q_norm, k_norm=k_norm, rotary_emb=rope, q_size=q_size, kv_size=kv_size, head_dim=128)
    state = fusion.prepare_qknorm_rope_fusion(layer)
    assert state is not None
    if reason == "empty":
        qkv, positions = qkv[:0], positions[:0]
    elif reason == "strided":
        qkv = qkv.T.contiguous().T
    else:
        qkv = qkv.float()

    assert fusion.maybe_fused_qknorm_rope(qkv, positions, q_norm, k_norm, rope, q_size, kv_size, 128, state) is None
    kernel.assert_not_called()


def test_prepare_skips_disabled_fusion(monkeypatch):
    enabled = _enable_fusion(monkeypatch)
    enabled.fuse_qknorm_rope = False

    assert fusion.prepare_qknorm_rope_fusion(SimpleNamespace()) is None
