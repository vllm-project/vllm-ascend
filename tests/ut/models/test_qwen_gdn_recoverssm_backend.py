# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for A3 and A5 RecoverSSM contracts and backend binding."""

from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn_recoverssm_backend as provider
from vllm_ascend.attention import recoverssm_gdn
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


@pytest.mark.parametrize("invalid", ["window", "precision", "heads"])
def test_invalid_a5_contract_is_an_initialization_error(monkeypatch, invalid):
    _patch_env(monkeypatch, AscendDeviceType.A5, torch.float16 if invalid == "precision" else torch.float32)
    config = _make_qwen4_exp_config(spec_tokens=32 if invalid == "window" else 3)
    if invalid == "heads":
        config.model_config.hf_text_config.linear_num_key_heads = 15
    with pytest.raises(ValueError):
        provider.resolve_recovery_contract(config)


@pytest.mark.parametrize(("tp", "total_hv"), [(2, 48), (2, 32), (1, 32)])
def test_a3_ascendc_backend_selection(monkeypatch, tp, total_hv):
    _patch_env(monkeypatch, AscendDeviceType.A3, torch.bfloat16)
    monkeypatch.delenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", raising=False)
    verify_fn, compact_fn, commit_fn = Mock(), Mock(), Mock()
    prep_exp, prep_meta = Mock(), Mock()
    fake_mod = NS(
        has_ascendc_recoverssm_ops=lambda: True,
        supports_verify_geometry=Mock(return_value=True),
        gdn_recoverssm_verify_bf16=verify_fn,
        gdn_recoverssm_compact=compact_fn,
        gdn_recoverssm_commit_bf16=commit_fn,
        prepare_verify_exp_a_log=prep_exp,
        prepare_verify_step_meta=prep_meta,
    )
    monkeypatch.setattr("vllm_ascend.ops.gdn_recoverssm_ascendc", fake_mod, raising=False)

    cfg = _make_qwen4_exp_config(tp=tp, dtype="bfloat16")
    cfg.model_config.hf_text_config.linear_num_value_heads = total_hv
    layers = [NS(use_gdn_recoverssm=True, vllm_config=cfg)]
    ops = provider.initialize_gdn_recoverssm_layers(layers, cfg)
    assert ops is not None
    assert layers[0]._gdn_recoverssm_verify is verify_fn
    assert ops.supports_fused_norm
    assert ops.prepare_step_meta is prep_meta
    fake_mod.supports_verify_geometry.assert_called_once_with(16 // tp, total_hv // tp, 128, 128, 4)
    assert layers[0]._gdn_recoverssm_bind_commit.keywords == {"compact": compact_fn, "commit": commit_fn}


def test_a3_missing_kernels_falls_back_unless_forced(monkeypatch):
    _patch_env(monkeypatch, AscendDeviceType.A3, torch.bfloat16)
    cfg = _make_qwen4_exp_config()
    fake_mod = NS(supports_verify_geometry=lambda *args: True, has_ascendc_recoverssm_ops=lambda: False)
    monkeypatch.setattr("vllm_ascend.ops.gdn_recoverssm_ascendc", fake_mod, raising=False)
    assert provider._try_load_ascendc_backend(cfg, strict=False) is None
    monkeypatch.setenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", "ascendc")
    with pytest.raises(RuntimeError, match="not available"):
        provider.initialize_gdn_recoverssm_layers([NS(use_gdn_recoverssm=True, vllm_config=cfg)], cfg)


def test_a3_commit_uses_shared_plan_and_respects_commit_conv(monkeypatch):
    prepare = Mock()
    monkeypatch.setattr(recoverssm_gdn, "prepare_commit_plan", prepare)
    compact, commit = Mock(), Mock()
    conv = torch.empty(2, 6, 1024, dtype=torch.bfloat16)
    if recoverssm_gdn.is_conv_state_dim_first():
        conv = conv.transpose(1, 2)
    checkpoint = torch.empty(2, 4, 128, 128, dtype=torch.bfloat16)
    replay = torch.empty(2, 4, 4, 257)
    layer = NS(kv_cache=(conv, checkpoint, replay), num_k_heads=2, tp_size=1)
    ctx = recoverssm_gdn.GDNRecoverSSMCommitContext.create(
        [layer],
        spec_query_len=4,
        max_num_reqs=1,
        bind_commit=partial(provider.bind_ascendc_commit, compact=compact, commit=commit),
    )
    plan = ctx.commit_plan
    mapping, table = torch.tensor([0]), torch.tensor([[1]])
    args = (torch.tensor([2]), torch.tensor([1]), torch.tensor([0, 4]))
    kw = dict(request_indices=mapping, block_table=table, num_computed_tokens=torch.tensor([3]), mamba_block_size=4)
    ctx.commit(*args, **kw, commit_conv=False)
    compact.assert_not_called()
    assert prepare.call_args.kwargs["request_indices"] is mapping
    assert prepare.call_args.kwargs["block_table"] is table
    assert commit.call_args.args[4] is plan.commit_lens
    assert commit.call_args.args[6] is plan.boundary_state_indices
    assert commit.call_args.args[7] is plan.boundary_recovery_lens
    assert commit.call_args.kwargs["align_mode"]
    ctx.commit(*args, **kw, commit_conv=True)
    compact.assert_called_once()
    assert compact.call_args.args[6] is plan.commit_lens
    assert prepare.call_count == commit.call_count == 2
