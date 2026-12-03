# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_ascend.models.qwen_gdn_recoverssm import validate_execution_config


def config(model="next", tp=2, dtype="auto", mtp=3):
    next_model = model == "next"
    hf = NS(
        model_type="qwen4_exp_text" if next_model else "qwen3_5_moe_text",
        linear_num_key_heads=16,
        linear_num_value_heads=48 if next_model else (64 if model == "397b" else 32),
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        num_hidden_layers=48 if next_model else (60 if model == "397b" else 40),
    )
    return NS(
        model_config=NS(hf_text_config=hf, dtype=torch.bfloat16),
        cache_config=NS(
            use_replayssm=True,
            mamba_ssm_cache_dtype=dtype,
            mamba_cache_dtype="auto",
            mamba_cache_mode="none",
            enable_prefix_caching=False,
        ),
        mamba_config=NS(enable_stochastic_rounding=False),
        kv_transfer_config=None,
        speculative_config=NS(num_speculative_tokens=mtp),
        parallel_config=NS(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )


def validate_target(monkeypatch, c, platform):
    from vllm_ascend.device import device_config
    from vllm_ascend.device.hardware import AscendDeviceType

    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: getattr(AscendDeviceType, platform.upper()))
    validate_execution_config(
        c, NS(gdn_recoverssm_backend="tilelang", gdn_recoverssm_execution_config=NS(capture_commit=True))
    )


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", ["auto", "float32", "bfloat16"])
def test_a5_next_supported(monkeypatch, tp, dtype):
    validate_target(monkeypatch, config(tp=tp, dtype=dtype), "a5")


@pytest.mark.parametrize("tp", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype", ["float32"])
def test_a3_397b_supported(monkeypatch, tp, dtype):
    validate_target(monkeypatch, config("397b", tp, dtype), "a3")


@pytest.mark.parametrize(
    "platform,model,tp,dtype,mtp",
    [
        ("a2", "next", 2, "float32", 3),
        ("a3", "397b", 4, "bfloat16", 3),
        ("a3", "397b", 4, "float32", 1),
        ("a5", "next", 3, "float32", 3),
        ("a3", "397b", 4, "auto", 3),
    ],
)
def test_unqualified_target_rejected_before_kernel_import(monkeypatch, platform, model, tp, dtype, mtp):
    with pytest.raises(ValueError):
        validate_target(monkeypatch, config(model, tp, dtype, mtp), platform)


def test_default_triton_remains_unrestricted():
    validate_execution_config(
        NS(), NS(gdn_recoverssm_backend="triton", gdn_recoverssm_execution_config=NS(capture_commit=False))
    )


def test_draft_config_does_not_inherit_target_execution():
    c = config()
    c.cache_config.use_replayssm = False
    c.speculative_config.draft_model_config = c.model_config
    validate_execution_config(
        c, NS(gdn_recoverssm_backend="tilelang", gdn_recoverssm_execution_config=NS(capture_commit=True))
    )


def test_disabled_recovery_is_rejected(monkeypatch):
    c = config()
    c.cache_config.use_replayssm = False
    with pytest.raises(ValueError, match="use-replayssm"):
        validate_target(monkeypatch, c, "a5")


@pytest.mark.parametrize("platform,model,tp", [("a3", "next", 2), ("a3", "35b", 4), ("a5", "397b", 4)])
def test_capability_does_not_depend_on_model_layer_count(monkeypatch, platform, model, tp):
    c = config(model, tp, "float32")
    c.model_config.hf_text_config.num_hidden_layers = 7
    validate_target(monkeypatch, c, platform)


@pytest.mark.parametrize("capture,enabled", [(True, True), (False, True), (True, False)])
def test_graph_installation_is_target_scoped(monkeypatch, capture, enabled):
    from vllm_ascend import ascend_config
    from vllm_ascend.models.qwen_gdn_recoverssm import configure_recovery_graphs
    from vllm_ascend.models.qwen_gdn_recoverssm_graph import QwenGDNRecoverSSMState

    original = object()
    c = config()
    c.cache_config.use_replayssm = enabled
    state = NS(recoverssm=original, vllm_config=c, max_num_reqs=160)
    monkeypatch.setattr(
        ascend_config, "get_ascend_config", lambda: NS(gdn_recoverssm_execution_config=NS(capture_commit=capture))
    )
    configure_recovery_graphs(state)
    if capture and enabled:
        assert isinstance(state.recoverssm, QwenGDNRecoverSSMState)
        assert state.recoverssm.executor.capacity == 160
    else:
        assert state.recoverssm is original
