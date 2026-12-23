# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""

from contextvars import ContextVar

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode

from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, get_current_hardware_profile
from vllm_ascend.utils import vllm_version_is

HISPARSE_GROUPED_QUERY_LEN = 6
hisparse_refill_capture = ContextVar("hisparse_refill_capture", default=False)


def uses_pooled_hisparse(vllm_config: VllmConfig) -> bool:
    """Detect the pooled indexer configuration before worker cache specs exist."""
    if getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is None:
        return False
    text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    pool_size = getattr(text_config, "index_kpool", None)
    return isinstance(pool_size, int) and pool_size > 1


def supports_pooled_hisparse(vllm_config: VllmConfig) -> bool:
    """Gate the qualified A5 packed NoPE and FP8 pooled-indexer geometry."""
    if not uses_pooled_hisparse(vllm_config):
        return False
    parallel = vllm_config.parallel_config
    text_config = vllm_config.model_config.hf_text_config
    return (
        vllm_config.cache_config.cache_dtype == "fp8"
        and vllm_config.attention_config.indexer_kv_dtype in ("fp8", "fp8_e4m3")
        and getattr(text_config, "index_kpool", None) == 4
        and getattr(text_config, "qk_rope_head_dim", None) == 0
        and parallel.data_parallel_size == 1
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and get_current_hardware_profile().device_adaptor_family is DeviceAdaptorFamily.FP8_OPTIMIZED
    )


def supports_hisparse_resident_decode_graph(vllm_config: VllmConfig) -> bool:
    return (
        supports_pooled_hisparse(vllm_config)
        and vllm_config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    )


def all_context_pages_on_device(metadata) -> bool:
    # Treat missing metadata as a miss: resident-only graphs cannot restore KV.
    field = "all_context_pages_resident" if vllm_version_is("0.35.0") else "all_context_pages_on_device"
    return getattr(metadata, field, False)
