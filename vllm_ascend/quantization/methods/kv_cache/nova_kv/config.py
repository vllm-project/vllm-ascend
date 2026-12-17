# SPDX-License-Identifier: Apache-2.0
"""Resolve NOVA-KV deployment constraints before allocating cache pages."""

from copy import copy
from pathlib import Path

import torch

from vllm_ascend.ascend_config import is_draft_config_context
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.methods.kv_cache.nova_kv import (
    MAX_CONTEXT_TOKENS,
    MAX_DECODE_REQUESTS,
    MAX_PREFILL_TOKENS,
    is_nova_kv,
)
from vllm_ascend.quantization.methods.kv_cache.nova_kv.codebook import validate_artifacts
from vllm_ascend.utils import enable_sp


def artifact_directory(model) -> Path:
    model_dir = Path(model.model)
    if not model_dir.is_dir():
        raise ValueError("NOVA-KV requires a local model directory with nova_kv/ artifacts")
    return model_dir / "nova_kv"


def configure_nova_kv_draft(target, draft) -> None:
    """Preserve resolved cache fields on draft copies without modifying the target."""
    if is_nova_kv(target):
        draft.cache_config = copy(draft.cache_config)
        draft.cache_config.cache_dtype = "bfloat16"


def _full_attention_files(text) -> set[str]:
    types = getattr(text, "layer_types", None)
    if types is None:
        interval = getattr(text, "full_attention_interval", 4)
        if interval < 1:
            raise ValueError("Invalid NOVA-KV full_attention_interval")
        layers = list(range(interval - 1, text.num_hidden_layers, interval))
    else:
        if len(types) != text.num_hidden_layers:
            raise ValueError("NOVA-KV requires one layer type per hidden layer")
        layers = [i for i, kind in enumerate(types) if kind == "full_attention"]
    if not layers:
        raise ValueError("NOVA-KV requires at least one full-attention layer")
    return {f"layer_{i:02d}.pt" for i in layers}


def _validate_gqa_model(config) -> None:
    model = config.model_config
    text = model.hf_text_config
    if getattr(text, "model_type", None) != "qwen3_5_text":
        raise ValueError("NOVA-KV currently supports dense Qwen text models with model_type=qwen3_5_text")
    if model.get_head_size() != 256:
        raise ValueError("NOVA-KV requires head_size=256")
    heads = model.get_num_attention_heads(config.parallel_config)
    kv_heads = model.get_num_kv_heads(config.parallel_config)
    if kv_heads < 1 or heads % kv_heads or not 1 <= heads // kv_heads <= 6:
        raise ValueError("NOVA-KV requires 1 to 6 query heads per KV head on each TP rank")
    if getattr(text, "sliding_window", None) or getattr(text, "attn_logit_softcapping", None):
        raise ValueError("NOVA-KV does not support sliding windows or attention logits soft capping")


def _validate_runtime(config) -> None:
    if not get_current_hardware_profile().supports(HardwareCapability.NOVA_KV_2BIT_CACHE):
        raise ValueError("NOVA-KV currently requires Ascend 950")
    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("NOVA-KV requires BF16 model activations")
    if getattr(config.quant_config, "enable_c8_quant", False):
        raise ValueError("NOVA-KV does not support C8 KV quantization")
    cache = config.cache_config
    if cache.kv_cache_dtype_skip_layers or cache.sliding_window_cache_dtype is not None:
        raise ValueError("NOVA-KV does not support KV cache dtype overrides or skipped layers")
    if config.scheduler_config.max_num_batched_tokens > MAX_PREFILL_TOKENS:
        raise ValueError(f"NOVA-KV requires max_num_batched_tokens <= {MAX_PREFILL_TOKENS}")
    spec = config.speculative_config
    if spec is not None:
        if getattr(spec, "method", None) != "mtp":
            raise ValueError("NOVA-KV speculative decoding requires Qwen MTP")
        if spec.kv_cache_dtype not in (None, "auto", "bfloat16"):
            raise ValueError("NOVA-KV requires a native BF16 MTP draft cache")
        if config.compilation_config.cudagraph_mode.name == "FULL_DECODE_ONLY" and getattr(
            spec, "enable_adaptive_verification", False
        ):
            raise ValueError("NOVA-KV MTP graphs require uniform verification batches")
    if config.kv_transfer_config is not None:
        raise ValueError("NOVA-KV does not support KV transfer")
    parallel = config.parallel_config
    if parallel.decode_context_parallel_size != 1 or parallel.prefill_context_parallel_size != 1:
        raise ValueError("NOVA-KV does not support context parallelism")
    if enable_sp(config):
        raise ValueError("NOVA-KV does not support FlashComm sequence parallelism")
    if (config.additional_config or {}).get("enable_kv_nz", False):
        raise ValueError("NOVA-KV requires the packed ND cache layout")
    # Recent vLLM versions use V2 unconditionally and removed the flag.
    if not getattr(config, "use_v2_model_runner", True):
        raise ValueError("NOVA-KV requires Model Runner V2")
    if config.scheduler_config.max_num_seqs > MAX_DECODE_REQUESTS:
        raise ValueError(f"NOVA-KV requires max_num_seqs <= {MAX_DECODE_REQUESTS}")
    if config.model_config.max_model_len > MAX_CONTEXT_TOKENS:
        raise ValueError(f"NOVA-KV currently supports at most {MAX_CONTEXT_TOKENS} context tokens")
    if config.compilation_config.cudagraph_mode.name not in ("NONE", "FULL_DECODE_ONLY"):
        raise ValueError("NOVA-KV requires cudagraph_mode NONE or FULL_DECODE_ONLY")
    if config.scheduler_config.async_scheduling or parallel.pipeline_parallel_size != 1:
        raise ValueError("NOVA-KV requires synchronous scheduling and pipeline parallel size 1")


def validate_nova_kv(config) -> None:
    """Validate only the target once the platform has resolved graph modes."""
    if is_draft_config_context():
        return
    if not is_nova_kv(config):
        return
    _validate_runtime(config)
    _validate_gqa_model(config)
    model = config.model_config
    validate_artifacts(model, artifact_directory(model), _full_attention_files(model.hf_text_config))
