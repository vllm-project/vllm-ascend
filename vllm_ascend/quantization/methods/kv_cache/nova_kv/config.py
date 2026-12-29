# SPDX-License-Identifier: Apache-2.0
"""Resolve NOVA-KV deployment constraints before allocating cache pages."""

from copy import copy

import torch

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.methods.kv_cache.nova_kv import HEAD_DIM, is_nova_kv
from vllm_ascend.quantization.methods.kv_cache.nova_kv.artifact import validate_model_codebooks

_MTP_CACHE_DTYPE = "bfloat16"


def verification_width(config) -> int:
    spec = getattr(config, "speculative_config", None)
    return 1 if spec is None else 1 + spec.num_speculative_tokens


def decode_capture_sizes(config) -> tuple[int, ...]:
    """Use the resolved decode buckets when vLLM separates prefill and decode sizes."""
    compilation = config.compilation_config
    if compilation.cudagraph_mode.name != "FULL_DECODE_ONLY":
        return ()
    sizes = getattr(compilation, "decode_cudagraph_capture_request_sizes", None)
    if sizes is not None:
        return tuple(sizes)
    # Older configurations express capture sizes in tokens, including draft queries.
    width = verification_width(config)
    tokens = getattr(compilation, "cudagraph_capture_sizes", None) or ()
    return tuple(sorted({(n + width - 1) // width for n in tokens}))


def _validate_nova_kv_gqa(config) -> None:
    model = config.model_config
    text = model.hf_text_config
    if getattr(text, "model_type", None) != "qwen3_5_text":
        raise ValueError("NOVA-KV currently supports dense Qwen text models with model_type=qwen3_5_text")
    if model.get_head_size() != HEAD_DIM:
        raise ValueError(f"NOVA-KV requires head_size={HEAD_DIM}")
    heads = model.get_num_attention_heads(config.parallel_config)
    kv_heads = model.get_num_kv_heads(config.parallel_config)
    if kv_heads < 1 or heads % kv_heads or not 1 <= heads // kv_heads <= 6:
        raise ValueError("NOVA-KV requires 1 to 6 query heads per KV head on each TP rank")


def _validate_nova_kv_common(config) -> None:
    if not get_current_hardware_profile().supports(HardwareCapability.NOVA_KV_2BIT_CACHE):
        raise ValueError("NOVA-KV currently requires Ascend 950")
    # Importing vllm_ascend.ops registers device operators. Keep ordinary
    # configurations out of that path and defer compiler imports to the worker.
    from vllm_ascend.ops.tilelang import HAS_TILELANG

    if not HAS_TILELANG:
        raise ValueError("NOVA-KV requires Ascend TileLang")
    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("NOVA-KV requires BF16 model activations")
    # ModelSlim can select an attention method independently of the weight quantizer.
    if any(
        getattr(config.quant_config, flag, False)
        for flag in ("enable_c8_quant", "enable_fa_quant", "enable_qfa_int8_quant", "enable_hif8_c8_quant")
    ):
        raise ValueError("NOVA-KV cannot be combined with C8 or another attention quantizer")
    cache = config.cache_config
    if cache.kv_cache_dtype_skip_layers or cache.sliding_window_cache_dtype is not None:
        raise ValueError("NOVA-KV does not support KV cache dtype overrides or skipped layers")
    spec = config.speculative_config
    if spec is not None:
        if spec.method != "mtp" or getattr(spec, "kv_cache_dtype", None) not in (None, "auto", _MTP_CACHE_DTYPE):
            raise ValueError("NOVA-KV speculative decoding requires Qwen MTP with a BF16 draft cache")
        if (
            getattr(spec, "enable_adaptive_verification", False)
            or getattr(spec, "num_speculative_tokens_per_batch_size", None) is not None
            or getattr(spec, "prefill_skip_draft_verification", False)
        ):
            raise ValueError("NOVA-KV MTP requires fixed-width verification")
        if hasattr(spec, "use_multi_module_mtp") and spec.use_multi_module_mtp():
            raise ValueError("NOVA-KV supports a single Qwen MTP module")
    if config.kv_transfer_config is not None:
        raise ValueError("NOVA-KV does not support KV transfer")
    parallel = config.parallel_config
    if parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
        raise ValueError("NOVA-KV does not support context parallelism")
    if parallel.pipeline_parallel_size != 1:
        raise ValueError("NOVA-KV requires pipeline parallel size 1")
    if config.compilation_config.cudagraph_mode.name not in ("NONE", "FULL_DECODE_ONLY"):
        raise ValueError("NOVA-KV requires cudagraph_mode NONE or FULL_DECODE_ONLY")


def validate_nova_kv(config) -> None:
    """Validate the target and keep the MTP draft on the native BF16 backend."""
    if not is_nova_kv(config):
        return
    if is_draft_config_context():
        # Ascend builds the draft runtime config from the target before applying
        # upstream draft overrides. The target may still own the cache config.
        config.cache_config = copy(config.cache_config)
        config.cache_config.cache_dtype = _MTP_CACHE_DTYPE
        return
    _validate_nova_kv_common(config)
    _validate_nova_kv_gqa(config)
    validate_model_codebooks(config.model_config)
    if config.speculative_config is not None:
        # vLLM applies this override to both the draft loader and the attention metadata builders.
        config.speculative_config.kv_cache_dtype = _MTP_CACHE_DTYPE
