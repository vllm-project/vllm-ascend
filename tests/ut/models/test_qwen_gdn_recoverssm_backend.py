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


def _make_qwen4_exp_config(tp=4, dtype="float32", spec_tokens=3, replayssm=True):
    hf = NS(
        model_type="qwen4_exp_text",
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_hidden_layers=60,
    )
    return NS(
        model_config=NS(hf_text_config=hf, architecture="Qwen4ExpForCausalLM", dtype=torch.bfloat16),
        cache_config=NS(
            use_replayssm=replayssm,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype=dtype,
            mamba_cache_mode="align",
            enable_prefix_caching=True,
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


@pytest.mark.parametrize("device_type", [AscendDeviceType.A5, AscendDeviceType.A2, AscendDeviceType.A3])
def test_qwen4_model_state_binds_tilelang_only_on_a5(monkeypatch, device_type):
    from vllm.v1.worker.gpu.model_states.recoverssm import RecoverSSMState

    from vllm_ascend.models.qwen4_exp.model_state import AscendQwen4ExpModelState

    _patch_env(monkeypatch, device_type, torch.bfloat16)
    seen_devices: list[torch.device | None] = []
    monkeypatch.setattr(
        provider,
        "_resolve_device_core_limits",
        lambda layers=(), device=None: (seen_devices.append(device), (28, 56))[1],
    )
    verify, binder = Mock(), Mock()
    monkeypatch.setattr(provider, "resolve_tilelang_ops", Mock(return_value=NS(verify=verify, bind_commit=binder)))

    layer = NS(use_gdn_recoverssm=True)
    cfg = _make_qwen4_exp_config(tp=4, dtype="bfloat16")
    cfg.compilation_config = NS(static_forward_context={"gdn.0": layer})
    state = AscendQwen4ExpModelState.__new__(AscendQwen4ExpModelState)
    state.vllm_config, state.device, state.max_num_reqs = cfg, torch.device("cpu"), 16
    upstream_state = RecoverSSMState()
    state.recoverssm = upstream_state
    state._init_gdn_recoverssm(NS(modules=lambda: [layer]))

    assert seen_devices == [torch.device("cpu")]
    assert state.recoverssm is upstream_state
    if device_type == AscendDeviceType.A5:
        assert layer._gdn_recoverssm_verify is verify and layer._gdn_recoverssm_bind_commit is not None
    else:
        assert layer._gdn_recoverssm_bind_commit is None


def test_a5_backend_load_and_missing_runtime_guard(monkeypatch):
    verify, binder = Mock(), Mock()
    monkeypatch.setattr(provider, "resolve_tilelang_ops", Mock(return_value=NS(verify=verify, bind_commit=binder)))
    ops = provider.load_gdn_recoverssm_backend(object())
    assert ops.verify is verify and isinstance(ops.bind_commit, partial)
    assert ops.bind_commit.func is provider.bind_commit and ops.bind_commit.keywords == {"binder": binder}

    monkeypatch.setattr(provider, "resolve_tilelang_ops", Mock(side_effect=ImportError("optional runtime")))
    with pytest.raises(ImportError, match="optional runtime"):
        provider.load_gdn_recoverssm_backend(object())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a5_contract_precision_core_caps_and_validation(monkeypatch, dtype):
    _patch_env(monkeypatch, AscendDeviceType.A5, dtype)
    dt_name = str(dtype).removeprefix("torch.")
    contract = provider.resolve_recovery_contract(
        _make_qwen4_exp_config(tp=4, dtype=dt_name), max_cube_blocks=28, max_vector_blocks=56
    )
    assert contract is not None and contract.state_dtype == dt_name
    assert (contract.max_cube_blocks, contract.max_vector_blocks) == (28, 56)

    with pytest.raises(ValueError):
        provider.resolve_recovery_contract(_make_qwen4_exp_config(spec_tokens=32))
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.float16)
    with pytest.raises(ValueError):
        provider.resolve_recovery_contract(_make_qwen4_exp_config())


def test_layer_init_is_idempotent_excludes_ple_and_forwards_core_limits(monkeypatch):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    monkeypatch.setattr(provider, "_resolve_device_core_limits", lambda layers, device=None: (28, 56))
    captured = []
    monkeypatch.setattr(
        provider,
        "load_gdn_recoverssm_backend",
        lambda c: (captured.append(c), provider.GDNRecoverSSMOps(verify=Mock(), bind_commit=Mock()))[1],
    )
    layers = [NS(use_gdn_recoverssm=True), NS(use_gdn_recoverssm=True), NS(use_gdn_recoverssm=False)]
    cfg = _make_qwen4_exp_config(tp=4, dtype="bfloat16")
    ops = provider.initialize_gdn_recoverssm_layers(layers, cfg)
    provider.initialize_gdn_recoverssm_layers(layers, cfg)
    assert len(captured) == 1 and (captured[0].max_cube_blocks, captured[0].max_vector_blocks) == (28, 56)
    assert layers[0]._gdn_recoverssm_ops is layers[1]._gdn_recoverssm_ops is ops
    assert not hasattr(layers[2], "_gdn_recoverssm_ops")


def test_register_gdn_recoverssm_warmup_forwards_real_cache_strides(monkeypatch):
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    _patch_env(monkeypatch, AscendDeviceType.A5, torch.bfloat16)
    conv_shape = (1536, 6) if is_conv_state_dim_first() else (6, 1536)
    conv = torch.zeros((4, *conv_shape), dtype=torch.bfloat16)
    checkpoint = torch.zeros((4, 8, 128, 128), dtype=torch.bfloat16)
    replay = torch.zeros((4, 8, 4, 257), dtype=torch.float32)
    ops_calls = []
    layer = NS(
        use_gdn_recoverssm=True,
        num_k_heads=2,
        tp_size=1,
        kv_cache=(conv, checkpoint, replay),
        A_log=torch.zeros(8, dtype=torch.float32),
        dt_bias=torch.zeros(8, dtype=torch.bfloat16),
        _gdn_recoverssm_ops=NS(register_warmup=lambda **kw: ops_calls.append(kw)),
    )
    cfg = _make_qwen4_exp_config(tp=1, dtype="bfloat16")
    cfg.compilation_config = NS(static_forward_context={"gdn.0": layer})
    cfg.scheduler_config = NS(max_num_seqs=16)
    kv_cfg = NS(kv_cache_groups=[NS(layer_names=["gdn.0"], kv_cache_spec=NS(block_size=1024))])
    provider.register_gdn_recoverssm_warmup(cfg, kv_cfg, None)
    assert len(ops_calls) == 1
    assert ops_calls[0]["checkpoint_stride"] == tuple(checkpoint.stride())
    assert ops_calls[0]["replay_stride"] == tuple(replay.stride())
    assert ops_calls[0]["align"] is True and ops_calls[0]["block_sizes"] == (1024,)
