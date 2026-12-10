# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Capture eligibility for sleep-managed ACL graphs."""

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# Keep the default off for other model implementations, including subclasses
# registered by external plugins. Qwen2 uses Transformers on newer vLLM pins.
_VALIDATED_QWEN_MODELS = {
    "qwen2": (
        "vllm.model_executor.models.qwen2.Qwen2ForCausalLM",
        "vllm.model_executor.models.transformers.TransformersForCausalLM",
    ),
    "qwen3": ("vllm.model_executor.models.qwen3.Qwen3ForCausalLM",),
    "qwen3_moe": ("vllm.model_executor.models.qwen3_moe.Qwen3MoeForCausalLM",),
}


def graph_offload_requested(config: VllmConfig) -> bool:
    """Use the upstream opt-in with the Ascend CaMem backend."""
    model = config.model_config
    return bool(
        model is not None
        and model.enable_sleep_mode
        and getattr(model, "sleep_mode_offload_cudagraph", False) is True
        and model.sleep_mode_backend == "camem"
        and config.compilation_config.cudagraph_mode != CUDAGraphMode.NONE
    )


def reuse_unsupported_reason(config: VllmConfig, runner: Any) -> str | None:
    """A support boundary, rather than a claim about other model combinations."""
    if not get_current_hardware_profile().supports(HardwareCapability.SLEEP_GRAPH_REUSE):
        return "hardware_not_validated"
    if config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
        return "requires_full_decode_only"
    if any(size not in (1, 2, 4, 8) for size in config.compilation_config.cudagraph_capture_sizes or ()):
        return "capture_sizes_not_validated"
    model = config.model_config
    if model.dtype != torch.bfloat16:
        return "requires_bfloat16"
    if getattr(model, "quantization", None) is not None:
        return "quantization_not_validated"
    runtime_type = type(getattr(runner, "model", None))
    runtime_name = f"{runtime_type.__module__}.{runtime_type.__name__}"
    if runtime_name not in _VALIDATED_QWEN_MODELS.get(model.hf_text_config.model_type, ()):
        return "model_not_validated"
    if model.is_multimodal_model or model.use_mla:
        return "attention_layout_not_validated"
    if config.speculative_config is not None or config.lora_config is not None:
        return "speculation_or_lora_not_validated"
    parallel = config.parallel_config
    if parallel.enable_expert_parallel:
        return "expert_parallel_not_validated"
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.tensor_parallel_size not in (1, 2)
    ):
        return "parallel_configuration_not_validated"
    if config.kv_transfer_config is not None:
        return "kv_transfer_not_validated"
    if getattr(config, "weight_transfer_config", None) is not None:
        return "weight_transfer_not_validated"
    cache = getattr(config, "cache_config", None)
    if cache is not None and cache.cache_dtype not in ("auto", "bfloat16"):
        return "kv_dtype_not_validated"
    offload = getattr(config, "offload_config", None)
    if offload is not None and (offload.uva.cpu_offload_gb or offload.prefetch.offload_group_size):
        return "weight_offload_not_validated"
    ascend = get_ascend_config()
    if parallel.enable_eplb or ascend.ascend_compilation_config.enable_super_kernel:
        return "dynamic_eplb_or_super_kernel_not_validated"
    # Keep graphs resident until the attention backend is known.
    attn_groups = getattr(runner, "attn_groups", None) or ()
    backends = {group.backend.__module__ for groups in attn_groups for group in groups}
    if backends != {"vllm_ascend.attention.attention_v1"}:
        return "attention_backend_not_validated"
    return None
