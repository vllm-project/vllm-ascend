# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified CPU tests for default-on TileLang contract resolution and backend binding."""

import sys
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily, get_hardware_profile
from vllm_ascend.models import qwen_gdn_recoverssm as policy
from vllm_ascend.models import qwen_gdn_recoverssm_backend as provider


def _make_config(model="next", tp=2, dtype="bfloat16", spec_tokens=3, replayssm=True):
    hf = (
        NS(
            model_type="qwen4_exp_text",
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            num_hidden_layers=48,
        )
        if model == "next"
        else NS(
            model_type="qwen3_5_moe_text",
            linear_num_key_heads=16,
            linear_num_value_heads=64,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            num_hidden_layers=60,
        )
    )
    return NS(
        model_config=NS(hf_text_config=hf, dtype=torch.bfloat16),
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

    monkeypatch.delenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", raising=False)
    monkeypatch.setattr(hp, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(policy, "_uses_gdn_recoverssm", lambda cfg: bool(cfg.cache_config.use_replayssm))
    monkeypatch.setattr(
        policy, "gdn_mamba_state_dtype_from_config", lambda cfg: (torch.bfloat16, ssm_torch_dtype, torch.float32)
    )


@pytest.mark.parametrize(
    ("model", "tp", "device_type", "ssm_dtype", "expected_family", "expected_order"),
    [
        ("next", 2, AscendDeviceType.A3, torch.bfloat16, GDNRecoverSSMTileLangFamily.A3, "backward"),
        ("next", 2, AscendDeviceType.A5, torch.bfloat16, GDNRecoverSSMTileLangFamily.A5, "forward"),
        ("next", 4, AscendDeviceType.A5, torch.float32, GDNRecoverSSMTileLangFamily.A5, "forward"),
    ],
)
def test_supported_targets_default_to_tilelang(
    monkeypatch, model, tp, device_type, ssm_dtype, expected_family, expected_order
):
    _patch_env(monkeypatch, device_type, ssm_dtype)
    contract = policy.resolve_recovery_contract(_make_config(model, tp))
    assert contract is not None
    assert contract.family is expected_family
    assert contract.commit_order == expected_order


def test_unsupported_device_a3_fp32_env_override_and_draft_fall_back_to_triton(monkeypatch):
    _patch_env(monkeypatch, AscendDeviceType.A2, torch.bfloat16)
    assert policy.resolve_recovery_contract(_make_config("next", 2)) is None

    _patch_env(monkeypatch, AscendDeviceType.A3, torch.float32)
    assert policy.resolve_recovery_contract(_make_config("397b", 4)) is None

    _patch_env(monkeypatch, AscendDeviceType.A3, torch.bfloat16)
    draft_cfg = _make_config()
    draft_cfg.speculative_config.draft_model_config = draft_cfg.model_config
    assert policy.resolve_recovery_contract(draft_cfg) is None

    monkeypatch.setenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", "triton")
    assert policy.resolve_recovery_contract(_make_config("next", 2)) is None


def test_backend_init_and_plan_vs_tensor_bindings(monkeypatch):
    from vllm_ascend.attention import recoverssm_gdn as contexts

    monkeypatch.delenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", raising=False)
    load = Mock(side_effect=AssertionError("disabled"))
    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", load)
    provider.initialize_gdn_recoverssm_backend(NS(use_gdn_recoverssm=False))
    load.assert_not_called()

    verify_fn, wrapped_compact, wrapped_commit = Mock(), Mock(), Mock()
    fake_kernels = NS(
        verify=verify_fn,
        bind_commit=None,
        wrap_compact=Mock(return_value=wrapped_compact),
        wrap_commit=Mock(return_value=wrapped_commit),
        supports_fused_norm=True,
        needs_exp_a_log=True,
        needs_step_meta=True,
        prepare_exp_a_log=Mock(),
        prepare_step_meta=Mock(),
    )
    monkeypatch.undo()
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang.qwen.gdn_recoverssm",
        NS(resolve_tilelang_ops=Mock(return_value=fake_kernels)),
    )
    ops = provider.load_gdn_recoverssm_backend(NS(family=GDNRecoverSSMTileLangFamily.A3, state_dtype="bfloat16"))
    assert ops.verify is verify_fn
    assert ops.supports_fused_norm is True
    assert ops.bind_commit.func is provider.bind_commit_with_plan
    assert ops.bind_commit.keywords == {"compact": wrapped_compact, "commit": wrapped_commit}

    monkeypatch.setattr(contexts, "is_conv_state_dim_first", lambda: False)
    step = Mock()
    binder = Mock(return_value=step)
    state = torch.empty(3, 16 * 16384 + 128)[:, : 16 * 16384].view(3, 16, 128, 128)
    replay = torch.empty(3, 16 * 1028 + 64)[:, : 16 * 1028].view(3, 16, 4, 257)
    layer = NS(kv_cache=[torch.empty(3, 6, 3072, dtype=torch.bfloat16), state, replay], num_k_heads=4, tp_size=1)
    ctx = contexts.GDNRecoverSSMCommitContext.create(
        [layer], spec_query_len=4, max_num_reqs=8, bind_commit=partial(provider.bind_commit, binder=binder)
    )
    assert binder.call_args.kwargs["plan"] is ctx.commit_plan.storage
    assert binder.call_args.kwargs["checkpoint"] is state
    ctx.commit(torch.tensor([2, 4], dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32), torch.tensor([0, 4, 8], dtype=torch.int32))
    step.assert_called_once()
