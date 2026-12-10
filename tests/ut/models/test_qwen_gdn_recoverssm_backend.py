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


@pytest.mark.parametrize("device_type", [AscendDeviceType.A5, AscendDeviceType.A2, AscendDeviceType.A3])
def test_qwen4_model_state_binds_tilelang_on_a5_and_retains_triton_elsewhere(monkeypatch, device_type):
    from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

    from vllm_ascend.attention.gdn_recoverssm_execution import AscendGDNRecoverSSMState
    from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

    _patch_env(monkeypatch, device_type, torch.bfloat16)
    seen_devices: list[torch.device | None] = []

    def fake_core_limits(layers=(), device=None):
        seen_devices.append(device)
        return (28, 56)

    monkeypatch.setattr(provider, "_resolve_device_core_limits", fake_core_limits)
    verify, binder = Mock(), Mock()
    monkeypatch.setattr(provider, "resolve_tilelang_ops", Mock(return_value=NS(verify=verify, bind_commit=binder)))

    layer = NS(use_gdn_recoverssm=True)
    cfg = _make_qwen4_exp_config(tp=4, dtype="bfloat16")
    cfg.compilation_config = NS(static_forward_context={"gdn.0": layer})

    state = AscendQwen4ExpModelState.__new__(AscendQwen4ExpModelState)
    state.vllm_config = cfg
    state.device = torch.device("cpu")
    state.max_num_reqs = 16
    upstream_state = RecoverSSMState()
    state.recoverssm = upstream_state

    model = NS(modules=lambda: [layer])
    state._init_gdn_recoverssm(model)

    assert seen_devices == [torch.device("cpu")]
    if device_type == AscendDeviceType.A5:
        assert isinstance(state.recoverssm, AscendGDNRecoverSSMState)
        assert layer._gdn_recoverssm_verify is verify
        assert layer._gdn_recoverssm_bind_commit is not None
    else:
        assert state.recoverssm is upstream_state
        assert layer._gdn_recoverssm_bind_commit is None


def test_mamba_hybrid_model_state_stays_physically_isolated_on_a5(monkeypatch):
    from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

    from vllm_ascend.attention.gdn_recoverssm_execution import AscendGDNRecoverSSMState
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.recoverssm = RecoverSSMState()
    assert not isinstance(state.recoverssm, AscendGDNRecoverSSMState)
    assert state.reserve_extra_graph_memory(None, 4096) == 4096
    assert state.capture_extra_graphs(None) == 0
    assert state.close_extra_graphs() is None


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
    monkeypatch.setattr(provider, "_resolve_device_core_limits", lambda layers, device=None: (28, 56))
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
