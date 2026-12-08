# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A5 RecoverSSM contracts and backend binding."""

from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn_recoverssm_backend as provider
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


def _make_qwen4_exp_config(
    tp=4,
    dtype="float32",
    spec_tokens=3,
    replayssm=True,
    *,
    model_type="qwen4_exp_text",
    architecture="Qwen4ExpForCausalLM",
):
    hf = NS(
        model_type=model_type,
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_hidden_layers=60,
    )
    return NS(
        model_config=NS(hf_text_config=hf, architecture=architecture, dtype=torch.bfloat16),
        cache_config=NS(
            use_replayssm=replayssm, mamba_cache_dtype="auto", mamba_ssm_cache_dtype=dtype, mamba_cache_mode="align"
        ),
        parallel_config=NS(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=NS(num_speculative_tokens=spec_tokens) if spec_tokens is not None else None,
    )


def _patch_env(monkeypatch, device_type, ssm_torch_dtype):
    from vllm_ascend.device import hardware_profile as hp

    monkeypatch.setattr(hp, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(provider, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(provider, "_gdn_checkpoint_dtype", lambda cfg: ssm_torch_dtype)


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType._310P])
def test_non_a5_hardware_retains_triton(monkeypatch, device_type):
    _patch_env(monkeypatch, device_type, torch.float32)
    assert provider.resolve_recovery_contract(_make_qwen4_exp_config()) is None


@pytest.mark.parametrize(
    "model_type,architecture",
    [
        ("qwen3_5_text", "Qwen3_5ForCausalLM"),
        ("qwen3_5_moe_text", "Qwen3_5MoeForCausalLM"),
    ],
)
def test_non_qwen4_exp_models_retain_triton_on_a5(monkeypatch, model_type, architecture):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    cfg = _make_qwen4_exp_config(dtype="bfloat16", model_type=model_type, architecture=architecture)
    assert provider.resolve_recovery_contract(cfg) is None


@pytest.mark.parametrize("registered", [False, True])
@pytest.mark.parametrize("model_type", ["qwen4_moe_text", "qwen4_exp_text"])
def test_qwen4_moe_requires_registered_qwen4_exp_model_class(monkeypatch, registered, model_type):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    monkeypatch.setattr(provider, "_is_registered_qwen4_exp_architecture", lambda arch: registered)
    cfg = _make_qwen4_exp_config(
        tp=2,
        dtype="bfloat16",
        model_type=model_type,
        architecture="Qwen4MoeForConditionalGeneration",
    )
    contract = provider.resolve_recovery_contract(cfg)
    if registered:
        assert contract is not None
        assert contract.state_dtype == "bfloat16"
    else:
        assert contract is None


def test_a5_backend_binds_full_tensor_commit_chain(monkeypatch):
    verify, binder = Mock(), Mock()
    monkeypatch.setattr(provider, "resolve_tilelang_ops", Mock(return_value=NS(verify=verify, bind_commit=binder)))
    ops = provider.load_gdn_recoverssm_backend(object())
    assert ops.verify is verify
    assert isinstance(ops.bind_commit, partial)
    assert ops.bind_commit.func is provider.bind_commit
    assert ops.bind_commit.keywords == {"binder": binder}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tp", [4, 8])
def test_a5_contract_selects_both_checkpoint_precisions(monkeypatch, dtype, tp):
    _patch_env(monkeypatch, AscendDeviceType.A5, dtype)
    contract = provider.resolve_recovery_contract(
        _make_qwen4_exp_config(tp=tp, dtype=str(dtype).removeprefix("torch."))
    )
    assert contract is not None
    assert contract.state_dtype == str(dtype).removeprefix("torch.")
    assert (contract.max_cube_blocks, contract.max_vector_blocks) == (32, 64)


def test_a5_contract_propagates_core_caps(monkeypatch):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    contract = provider.resolve_recovery_contract(
        _make_qwen4_exp_config(tp=4, dtype="bfloat16"),
        max_cube_blocks=28,
        max_vector_blocks=56,
    )
    assert contract is not None
    assert (contract.max_cube_blocks, contract.max_vector_blocks) == (28, 56)


def test_layer_init_forwards_detected_npu_core_limits(monkeypatch):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    monkeypatch.setattr(provider, "_resolve_device_core_limits", lambda layers: (28, 56))
    captured = []

    def fake_load(contract):
        captured.append(contract)
        return provider.GDNRecoverSSMOps(verify=Mock(), bind_commit=Mock())

    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", fake_load)
    layers = [NS(use_gdn_recoverssm=True)]
    provider.initialize_gdn_recoverssm_layers(layers, _make_qwen4_exp_config(tp=4, dtype="bfloat16"))
    assert len(captured) == 1
    assert (captured[0].max_cube_blocks, captured[0].max_vector_blocks) == (28, 56)


def test_a5_missing_runtime_fails_without_silent_backend_change(monkeypatch):
    monkeypatch.setattr(provider, "resolve_tilelang_ops", Mock(side_effect=ImportError("optional runtime")))
    with pytest.raises(ImportError, match="optional runtime"):
        provider.load_gdn_recoverssm_backend(object())


def test_group_binding_is_idempotent_and_excludes_ple(monkeypatch):
    resolve = Mock(return_value=None)
    monkeypatch.setattr(provider, "resolve_recovery_contract", resolve)
    layers = [NS(use_gdn_recoverssm=True), NS(use_gdn_recoverssm=True), NS(use_gdn_recoverssm=False)]
    ops = provider.initialize_gdn_recoverssm_layers(layers, object())
    provider.initialize_gdn_recoverssm_layers(layers, object())
    resolve.assert_called_once()
    assert layers[0]._gdn_recoverssm_ops is layers[1]._gdn_recoverssm_ops is ops
    assert not hasattr(layers[2], "_gdn_recoverssm_ops")


@pytest.mark.parametrize("invalid", ["window", "precision", "heads"])
def test_invalid_a5_contract_is_an_initialization_error(monkeypatch, invalid):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.float16 if invalid == "precision" else torch.float32)
    config = _make_qwen4_exp_config(spec_tokens=32 if invalid == "window" else 3)
    if invalid == "heads":
        config.model_config.hf_text_config.linear_num_key_heads = 15
    with pytest.raises(ValueError):
        provider.resolve_recovery_contract(config)
