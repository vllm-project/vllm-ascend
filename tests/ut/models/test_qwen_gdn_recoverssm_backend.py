# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for Ascend A3 FP32 TileLang GDN RecoverSSM contract and backend binding."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import GDNRecoverSSMTileLangFamily, get_hardware_profile
from vllm_ascend.models import qwen_gdn_recoverssm as policy
from vllm_ascend.models import qwen_gdn_recoverssm_backend as provider


def _make_397b_config(tp=4, dtype="float32", spec_tokens=3, replayssm=True):
    hf = NS(
        model_type="qwen3_5_moe_text",
        linear_num_key_heads=16,
        linear_num_value_heads=64,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_hidden_layers=60,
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


@pytest.mark.parametrize("tp", [4, 8])
def test_a3_397b_fp32_defaults_to_tilelang(monkeypatch, tp):
    _patch_env(monkeypatch, AscendDeviceType.A3, torch.float32)
    contract = policy.resolve_recovery_contract(_make_397b_config(tp=tp))
    assert contract is not None
    assert contract.family is GDNRecoverSSMTileLangFamily.A3
    assert contract.state_dtype == "float32"
    assert contract.commit_order == "forward"


def test_unsupported_device_dtype_or_env_override_falls_back_to_triton(monkeypatch):
    _patch_env(monkeypatch, AscendDeviceType.A2, torch.float32)
    assert policy.resolve_recovery_contract(_make_397b_config(tp=4)) is None

    _patch_env(monkeypatch, AscendDeviceType.A3, torch.bfloat16)
    assert policy.resolve_recovery_contract(_make_397b_config(tp=4, dtype="bfloat16")) is None

    _patch_env(monkeypatch, AscendDeviceType.A3, torch.float32)
    monkeypatch.setenv("VLLM_ASCEND_GDN_RECOVERSSM_BACKEND", "triton")
    assert policy.resolve_recovery_contract(_make_397b_config(tp=4)) is None


def test_a3_fp32_backend_binds_compact_and_commit_onto_shared_plan(monkeypatch):
    verify_fn, compact_fn, commit_fn = Mock(), Mock(), Mock()
    fake_kernels = NS(
        verify=verify_fn,
        bind_commit=None,
        wrap_compact=None,
        wrap_commit=None,
        compact=compact_fn,
        commit=commit_fn,
        supports_fused_norm=False,
        needs_exp_a_log=False,
        needs_step_meta=False,
        prepare_exp_a_log=None,
        prepare_step_meta=None,
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang.qwen.gdn_recoverssm",
        NS(resolve_tilelang_ops=Mock(return_value=fake_kernels)),
    )
    ops = provider.load_gdn_recoverssm_backend(NS(family=GDNRecoverSSMTileLangFamily.A3, state_dtype="float32"))
    assert ops.verify is verify_fn
    assert ops.bind_commit.func is provider.bind_commit_with_plan
    assert ops.bind_commit.keywords == {"compact": compact_fn, "commit": commit_fn}
