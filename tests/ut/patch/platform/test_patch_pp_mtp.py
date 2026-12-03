# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from vllm.config import ParallelConfig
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


def test_pp_mtp_patch_reentry():
    verify = ModelConfig.verify_with_parallel_config
    _apply_patch()
    _patch_model_config_validation()
    assert ModelConfig.verify_with_parallel_config is verify


@pytest.fixture
def gqa_model_config(monkeypatch):
    monkeypatch.setattr(ModelConfig, "using_transformers_backend", lambda _self: False)
    registry = SimpleNamespace(is_pp_supported_model=lambda *_args: False)
    monkeypatch.setattr(ModelConfig, "registry", property(lambda _self: registry))
    model = ModelConfig.__new__(ModelConfig)
    model.hf_config = SimpleNamespace(model_type="qwen4_exp")
    model.hf_text_config = model.hf_config
    model.runner = "generate"
    model.model_arch_config = SimpleNamespace(
        total_num_attention_heads=24,
        total_num_kv_heads=2,
        is_deepseek_mla=False,
        num_experts=512,
        architectures=["Qwen4ExpForCausalLM"],
    )
    model.multimodal_config = None
    return model


@pytest.mark.parametrize(
    "tp,pcp,dcp,error",
    [
        (1, 4, 4, None),
        (1, 8, 8, None),
        (2, 4, 4, None),
        (2, 8, 8, None),
        (4, 2, 2, None),
        (1, 4, 1, None),
        (1, 1, 1, None),
        (4, 1, 2, None),
        (2, 1, 2, "greater than"),
        (4, 1, 4, "exceeds the maximum"),
        (4, 2, 8, "exceeds the maximum"),
    ],
)
def test_model_config_dcp_validation_follows_parallel_axis(gqa_model_config, tp, pcp, dcp, error):
    parallel = ParallelConfig(
        tensor_parallel_size=tp,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=dcp,
        distributed_executor_backend="mp",
    )
    before = vars(parallel).copy()
    with pytest.raises(ValueError, match=error) if error else nullcontext():
        ModelConfig.verify_with_parallel_config(gqa_model_config, parallel)
    assert vars(parallel) == before


@pytest.mark.parametrize(
    "check,error_type,message",
    [
        ("tp", ValueError, "must be divisible by tensor parallel size"),
        ("pp", NotImplementedError, "Pipeline parallelism is not supported"),
        ("ep", ValueError, "Number of experts"),
        ("mm_shm", ValueError, "mm_tensor_ipc='torch_shm'"),
        ("tp_dcp_heads", ValueError, "query heads per KV head"),
    ],
)
def test_pcp_dcp_keeps_other_model_validation(gqa_model_config, check, error_type, message):
    kwargs = {"prefill_context_parallel_size": 4, "decode_context_parallel_size": 4}
    if check == "tp":
        kwargs["tensor_parallel_size"] = 5
    elif check == "pp":
        kwargs["pipeline_parallel_size"] = 2
    elif check == "ep":
        kwargs["enable_expert_parallel"] = True
        gqa_model_config.model_arch_config.num_experts = 0
    elif check == "mm_shm":
        # This check follows the GQA/DCP branch in the original validator.
        gqa_model_config.multimodal_config = SimpleNamespace(mm_tensor_ipc="torch_shm")
    elif check == "tp_dcp_heads":
        kwargs.update(tensor_parallel_size=12, prefill_context_parallel_size=1)
        gqa_model_config.model_arch_config.total_num_attention_heads = 12
    parallel = ParallelConfig(distributed_executor_backend="mp", **kwargs)
    before = vars(parallel).copy()
    with pytest.raises(error_type, match=message):
        ModelConfig.verify_with_parallel_config(gqa_model_config, parallel)
    assert vars(parallel) == before


@pytest.mark.parametrize("pcp", [4, 8])
@pytest.mark.parametrize("mla", [False, True])
def test_pcp_dcp_composes_with_local_drafter_pp_validation(gqa_model_config, pcp, mla):
    gqa_model_config.hf_config.model_type = "qwen4_exp_mtp"
    gqa_model_config.runner = "draft"
    gqa_model_config.model_arch_config.is_deepseek_mla = mla
    parallel = ParallelConfig(
        pipeline_parallel_size=2,
        prefill_context_parallel_size=pcp,
        decode_context_parallel_size=pcp,
        distributed_executor_backend="mp",
    )
    before = vars(parallel).copy()
    ModelConfig.verify_with_parallel_config(gqa_model_config, parallel)
    assert vars(parallel) == before


def test_partial_pcp_dcp_groups_remain_rejected():
    with pytest.raises(ValueError, match="valid DCP sizes"):
        ParallelConfig(
            prefill_context_parallel_size=4,
            decode_context_parallel_size=2,
            distributed_executor_backend="mp",
        )
