# SPDX-License-Identifier: Apache-2.0
"""Resolve NOVA-KV deployment constraints before allocating cache pages."""

from pathlib import Path

import torch
from vllm.triton_utils import HAS_TRITON
from vllm.v1.attention.backend import AttentionType

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.quantization.methods.kv_cache.nova_kv import (
    HEAD_DIM,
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


def layer_filename(layer_id: int) -> str:
    return f"layer_{layer_id:02d}.pt"


def full_attention_layers(text) -> set[int]:
    """The codebook directory and the registered GQA layers must cover the same layer IDs."""
    types = getattr(text, "layer_types", None)
    if types is None:
        interval = getattr(text, "full_attention_interval", 4)
        if interval < 1:
            raise ValueError("Invalid NOVA-KV full_attention_interval")
        layers = set(range(interval - 1, text.num_hidden_layers, interval))
    else:
        if len(types) != text.num_hidden_layers:
            raise ValueError("NOVA-KV requires one layer type per hidden layer")
        layers = {i for i, kind in enumerate(types) if kind == "full_attention"}
    if not layers:
        raise ValueError("NOVA-KV requires at least one full-attention layer")
    return layers


def decode_capture_sizes(config) -> tuple[int, ...]:
    """Use the resolved decode buckets when vLLM separates prefill and decode sizes."""
    compilation = config.compilation_config
    if compilation.cudagraph_mode.name != "FULL_DECODE_ONLY":
        return ()
    sizes = getattr(compilation, "decode_cudagraph_capture_request_sizes", None)
    return tuple(sizes or getattr(compilation, "cudagraph_capture_sizes", None) or ())


def validate_nova_kv_selector(selected_backend, selector) -> None:
    """Reject incompatible per-layer overrides before the platform's backend lookup."""
    if selected_backend is not None and getattr(selected_backend, "name", selected_backend) != "CUSTOM":
        raise ValueError("NOVA-KV conflicts with an explicitly selected attention backend")
    if any(getattr(selector, flag, False) for flag in ("use_mla", "use_sparse", "use_compress", "use_pcp")):
        raise ValueError("NOVA-KV requires dense decoder attention without context parallelism")


def _validate_gqa_model(config) -> None:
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
    if getattr(text, "sliding_window", None) or getattr(text, "attn_logit_softcapping", None):
        raise ValueError("NOVA-KV does not support sliding windows or attention logits soft capping")


def _validate_dependencies() -> None:
    if not get_current_hardware_profile().supports(HardwareCapability.NOVA_KV_2BIT_CACHE):
        raise ValueError("NOVA-KV currently requires Ascend 950")
    # Importing vllm_ascend.ops registers device operators. Keep ordinary
    # configurations out of that path and defer compiler imports to the worker.
    from vllm_ascend.ops.tilelang import HAS_TILELANG

    if not HAS_TRITON or not HAS_TILELANG:
        raise ValueError("NOVA-KV requires Triton and Ascend TileLang")


def _validate_runtime(config) -> None:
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
    if config.scheduler_config.max_num_batched_tokens > MAX_PREFILL_TOKENS:
        raise ValueError(f"NOVA-KV requires max_num_batched_tokens <= {MAX_PREFILL_TOKENS}")
    if config.speculative_config is not None:
        raise ValueError("NOVA-KV does not support speculative decoding")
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
    if max(decode_capture_sizes(config), default=0) > MAX_DECODE_REQUESTS:
        raise ValueError(f"NOVA-KV decode graph capture sizes must not exceed {MAX_DECODE_REQUESTS}")
    if config.scheduler_config.async_scheduling or parallel.pipeline_parallel_size != 1:
        raise ValueError("NOVA-KV requires synchronous scheduling and pipeline parallel size 1")


def validate_nova_kv(config) -> None:
    """Check the deployment after the platform has resolved graph sizes."""
    if not is_nova_kv(config):
        return
    _validate_dependencies()
    _validate_runtime(config)
    _validate_gqa_model(config)
    model = config.model_config
    expected = {layer_filename(i) for i in full_attention_layers(model.hf_text_config)}
    validate_artifacts(model, artifact_directory(model), expected)


def validate_nova_kv_attention(
    *,
    attn_type: str,
    kv_sharing_target_layer_name: str | None,
    sliding_window: int | None,
    alibi_slopes: list[float] | None,
    sinks: torch.Tensor | None,
    logits_soft_cap: float | None,
    head_size: int,
    num_queries_per_kv: int,
) -> None:
    """Check the effective per-layer attention settings before allocating device tensors."""
    if attn_type != AttentionType.DECODER or kv_sharing_target_layer_name is not None:
        raise ValueError("NOVA-KV requires full decoder attention without cross-layer KV sharing")
    if sliding_window is not None or alibi_slopes is not None or sinks is not None or logits_soft_cap:
        raise ValueError("NOVA-KV does not support sliding windows, ALiBi, sinks or logits soft capping")
    if head_size != HEAD_DIM or not 1 <= num_queries_per_kv <= 6:
        raise ValueError("NOVA-KV requires D256 with 1 to 6 query heads per KV head")
