# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU coverage for the ACL graph validation diagnostics."""

from types import SimpleNamespace

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.device_allocator import graph_reuse as module
from vllm_ascend.device_allocator.graph_reuse import (
    graph_offload_requested,
    reuse_unsupported_reason,
)

_QWEN2_MODULE = "vllm.model_executor.models.qwen2"
_QWEN2 = type("Qwen2ForCausalLM", (), {"__module__": _QWEN2_MODULE})


@pytest.fixture
def case(monkeypatch):
    model_config = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(model_type="qwen2"),
        is_multimodal_model=False,
        use_mla=False,
    )
    config = SimpleNamespace(
        model_config=model_config,
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY, cudagraph_capture_sizes=[1, 2, 4, 8]
        ),
        parallel_config=SimpleNamespace(
            enable_eplb=False,
            enable_expert_parallel=False,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    backend = type("AscendAttentionBackend", (), {"__module__": "vllm_ascend.attention.attention_v1"})
    runner = SimpleNamespace(model=_QWEN2(), attn_groups=[[SimpleNamespace(backend=backend)]])
    monkeypatch.setattr(
        module, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda capability: True)
    )
    monkeypatch.setattr(
        module,
        "get_ascend_config",
        lambda: SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False)),
    )
    return SimpleNamespace(config=config, runner=runner)


def test_undeclared_model_reports_validation_diagnostic(case):
    # A plugin subclass does not inherit the application's validation.
    case.runner.model = type("ExtendedQwen2", (_QWEN2,), {})()
    assert reuse_unsupported_reason(case.config, case.runner) == "model_not_validated"


def test_qwen_config_must_match_loaded_implementation(case):
    case.config.model_config.hf_text_config.model_type = "qwen3"
    assert reuse_unsupported_reason(case.config, case.runner) == "model_not_validated"
    case.config.model_config.hf_text_config.model_type = "qwen2"
    # The newer upstream pin uses this implementation for Qwen2.
    transformers_model = type("TransformersForCausalLM", (), {"__module__": "vllm.model_executor.models.transformers"})
    case.runner.model = transformers_model()
    assert reuse_unsupported_reason(case.config, case.runner) is None


@pytest.mark.parametrize(
    "attn_metadata",
    [{}, {"attn_groups": []}, {"attn_groups": None}],
    ids=["missing", "empty", "unset"],
)
def test_uninitialized_attention_groups_report_validation_diagnostic(case, attn_metadata):
    runner = SimpleNamespace(model=case.runner.model, **attn_metadata)
    assert reuse_unsupported_reason(case.config, runner) == "attention_backend_not_validated"


@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallelism_above_one_is_not_validated(case, tp):
    case.config.parallel_config.tensor_parallel_size = tp
    assert reuse_unsupported_reason(case.config, case.runner) == "parallel_configuration_not_validated"


@pytest.mark.parametrize(
    "feature,reason",
    [
        ("eplb", "dynamic_eplb_or_super_kernel_not_validated"),
        ("ep", "expert_parallel_not_validated"),
        ("lora", "speculation_or_lora_not_validated"),
        ("mode", "requires_full_decode_only"),
        ("capture_size", "capture_sizes_not_validated"),
    ],
)
def test_unsupported_combination_has_reason(case, feature, reason):
    if feature == "eplb":
        case.config.parallel_config.enable_eplb = True
    elif feature == "ep":
        case.config.parallel_config.enable_expert_parallel = True
    elif feature == "lora":
        case.config.lora_config = object()
    elif feature == "mode":
        case.config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    else:
        case.config.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8, 16]
    assert reuse_unsupported_reason(case.config, case.runner) == reason


def test_reuse_uses_the_upstream_opt_in_with_camem(case):
    config = case.config
    config.model_config.enable_sleep_mode = True
    config.model_config.sleep_mode_backend = "camem"
    assert not graph_offload_requested(config)
    config.model_config.sleep_mode_offload_cudagraph = True
    assert graph_offload_requested(config)
    config.model_config.sleep_mode_backend = "cumem"
    assert not graph_offload_requested(config)
