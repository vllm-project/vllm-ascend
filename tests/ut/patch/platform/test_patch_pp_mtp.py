# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from vllm.config.model import ModelConfig

from vllm_ascend.patch.platform.patch_pp_mtp import (
    _apply_patch,
    _patch_model_config_validation,
)


@pytest.mark.parametrize(
    "model_type,architecture",
    [
        ("qwen3_5_mtp", "Qwen3_5MTP"),
        ("qwen3", "DSparkDraftModel"),
        ("qwen3", "Qwen3DSparkModel"),
        ("kimi_k3", "K3DSparkModel"),
    ],
)
def test_model_config_validates_local_drafter_as_single_pp_rank(monkeypatch, model_type, architecture):
    fake_registry = SimpleNamespace(
        is_pp_supported_model=lambda _architectures, _model_config: False,
    )
    monkeypatch.setattr(ModelConfig, "registry", property(lambda _self: fake_registry))

    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_config = SimpleNamespace(model_type=model_type)
    model_config.runner = "draft"
    model_config.model_arch_config = SimpleNamespace(
        total_num_attention_heads=1,
        architectures=[architecture],
    )
    model_config.multimodal_config = None

    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        pipeline_parallel_size=2,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        # Both supported vLLM lanes read this during model/parallel validation.
        enable_hc_sp=False,
    )

    ModelConfig.verify_with_parallel_config(model_config, parallel_config)
    assert parallel_config.pipeline_parallel_size == 2


def test_model_config_keeps_target_model_pp_validation(monkeypatch):
    fake_registry = SimpleNamespace(
        is_pp_supported_model=lambda _architectures, _model_config: False,
    )
    monkeypatch.setattr(ModelConfig, "registry", property(lambda _self: fake_registry))

    model_config = ModelConfig.__new__(ModelConfig)
    model_config.hf_config = SimpleNamespace(model_type="qwen3_5_mtp")
    model_config.runner = "generate"
    model_config.model_arch_config = SimpleNamespace(
        total_num_attention_heads=1,
        architectures=["UnsupportedForPP"],
    )

    parallel_config = SimpleNamespace(
        tensor_parallel_size=1,
        enable_expert_parallel=False,
        enable_eplb=False,
        pipeline_parallel_size=2,
        decode_context_parallel_size=1,
        # Both supported vLLM lanes read this during model/parallel validation.
        enable_hc_sp=False,
    )

    with pytest.raises(NotImplementedError):
        ModelConfig.verify_with_parallel_config(model_config, parallel_config)


def test_qsa_pcp_axis_dcp_keeps_runtime_size_and_other_head_checks(monkeypatch):
    config = ModelConfig.__new__(ModelConfig)
    config._architecture = "Qwen4ExpForConditionalGeneration"
    config.hf_config = config.hf_text_config = SimpleNamespace(layer_types=["indexed_attention"], indexer_n_heads=16)
    config.model_arch_config = SimpleNamespace(
        total_num_attention_heads=24,
        total_num_kv_heads=2,
        architectures=[config._architecture],
    )
    config.multimodal_config = None
    monkeypatch.setattr(ModelConfig, "use_mla", property(lambda _self: False))
    parallel = SimpleNamespace(
        tensor_parallel_size=1,
        prefill_context_parallel_size=2,
        decode_context_parallel_size=2,
        enable_expert_parallel=False,
        enable_eplb=False,
        pipeline_parallel_size=1,
        enable_hc_sp=False,
    )
    config.verify_with_parallel_config(parallel)
    assert parallel.decode_context_parallel_size == 2
    parallel.tensor_parallel_size = 5
    with pytest.raises(ValueError, match="attention heads.*divisible"):
        config.verify_with_parallel_config(parallel)
    parallel.tensor_parallel_size = 1
    parallel.prefill_context_parallel_size = 1
    with pytest.raises(ValueError, match="GQA/MQA"):
        config.verify_with_parallel_config(parallel)
    parallel.prefill_context_parallel_size = 2
    config.hf_text_config.layer_types = ["full_attention"]
    with pytest.raises(ValueError, match="GQA/MQA"):
        config.verify_with_parallel_config(parallel)


def test_pp_mtp_patch_reentry():
    _apply_patch()
    _patch_model_config_validation()
