# SPDX-License-Identifier: Apache-2.0
"""Runtime constraints for the NOVA-KV attention backend."""

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv import (
    MAX_CONTEXT_TOKENS,
    MAX_DECODE_REQUESTS,
    MAX_PREFILL_TOKENS,
)
from vllm_ascend.utils import enable_sp


def validate_nova_kv(config):
    """Validate the resolved model, scheduler and graph configuration."""
    if config.model_config.dtype != torch.bfloat16:
        raise ValueError("NOVA-KV requires BF16 model activations")
    if config.model_config.hf_text_config.model_type != "qwen3_5_text":
        raise ValueError("NOVA-KV currently supports Qwen3.5 dense text models")
    if config.scheduler_config.max_num_batched_tokens > MAX_PREFILL_TOKENS:
        raise ValueError(f"NOVA-KV requires max_num_batched_tokens <= {MAX_PREFILL_TOKENS}")
    spec = config.speculative_config
    if spec is not None:
        if getattr(spec, "method", None) != "mtp":
            raise ValueError("NOVA-KV speculative decoding requires Qwen MTP")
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
    if config.cache_config.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("NOVA-KV requires --kv-cache-dtype auto or bfloat16")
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
