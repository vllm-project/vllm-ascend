# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS

import pytest

from vllm_ascend.models.qwen_gdn_recoverssm_config import validate_execution_config, validate_recovery_target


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
        model_config=NS(hf_text_config=hf),
        cache_config=NS(use_replayssm=True, mamba_ssm_cache_dtype=dtype),
        speculative_config=NS(num_speculative_tokens=mtp),
        parallel_config=NS(tensor_parallel_size=tp),
    )


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", ["auto", "float32", "bfloat16"])
def test_a5_next_supported(tp, dtype):
    validate_recovery_target(config(tp=tp, dtype=dtype), "a5", tilelang=True)


@pytest.mark.parametrize("tp", [4, 8])
@pytest.mark.parametrize("dtype", ["float32"])
def test_a3_397b_supported(tp, dtype):
    validate_recovery_target(config("397b", tp, dtype), "a3", tilelang=True)


@pytest.mark.parametrize(
    "platform,model,tp,dtype,mtp",
    [
        ("a3", "next", 2, "float32", 3),
        ("a3", "35b", 4, "float32", 3),
        ("a5", "397b", 4, "float32", 3),
        ("a2", "next", 2, "float32", 3),
        ("a3", "397b", 2, "float32", 3),
        ("a3", "397b", 4, "bfloat16", 3),
        ("a3", "397b", 4, "float32", 1),
        ("a5", "next", 3, "float32", 3),
        ("a3", "397b", 4, "auto", 3),
    ],
)
def test_unqualified_target_rejected_before_kernel_import(platform, model, tp, dtype, mtp):
    with pytest.raises(ValueError):
        validate_recovery_target(config(model, tp, dtype, mtp), platform, tilelang=True)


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


def test_disabled_recovery_is_rejected():
    c = config()
    c.cache_config.use_replayssm = False
    with pytest.raises(ValueError, match="use-replayssm"):
        validate_recovery_target(c, "a5", tilelang=True)
