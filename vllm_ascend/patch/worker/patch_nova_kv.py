# SPDX-License-Identifier: Apache-2.0
"""Select the opt-in NOVA backend before Attention constructs its implementation."""

import inspect
from functools import wraps

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention.attention import Attention

from vllm_ascend.ascend_config import NovaKVConfig, is_draft_config_context
from vllm_ascend.quantization.methods.kv_cache.nova_kv import (
    MAX_CONTEXT_TOKENS,
    MAX_DECODE_REQUESTS,
    MAX_PREFILL_TOKENS,
)
from vllm_ascend.utils import enable_sp

_ORIGINAL_INIT = Attention.__init__
_INIT_SIGNATURE = inspect.signature(_ORIGINAL_INIT)


def _validate(config):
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
    if not config.use_v2_model_runner:
        raise ValueError("NOVA-KV requires Model Runner V2")
    if config.scheduler_config.max_num_seqs > MAX_DECODE_REQUESTS:
        raise ValueError(f"NOVA-KV requires max_num_seqs <= {MAX_DECODE_REQUESTS}")
    if config.model_config.max_model_len > MAX_CONTEXT_TOKENS:
        raise ValueError(f"NOVA-KV currently supports at most {MAX_CONTEXT_TOKENS} context tokens")
    if config.compilation_config.cudagraph_mode.name not in ("NONE", "FULL_DECODE_ONLY"):
        raise ValueError("NOVA-KV requires cudagraph_mode NONE or FULL_DECODE_ONLY")
    if config.scheduler_config.async_scheduling or parallel.pipeline_parallel_size != 1:
        raise ValueError("NOVA-KV requires synchronous scheduling and pipeline parallel size 1")


@wraps(_ORIGINAL_INIT)
def nova_init(self, *args, **kwargs):
    config = get_current_vllm_config()
    raw_options = (config.additional_config or {}).get("nova_kv")
    if raw_options is None or is_draft_config_context():
        return _ORIGINAL_INIT(self, *args, **kwargs)
    NovaKVConfig(**raw_options)
    _validate(config)
    arguments = _INIT_SIGNATURE.bind(self, *args, **kwargs)
    if arguments.arguments.get("logits_soft_cap") not in (None, 0):
        raise ValueError("NOVA-KV does not support attention logits soft capping")
    head_size_v = arguments.arguments.get("head_size_v")
    if head_size_v is not None and head_size_v != arguments.arguments["head_size"]:
        raise ValueError("NOVA-KV requires equal key and value head dimensions")
    from vllm_ascend.attention.nova_kv import NovaAttentionBackend

    backend = NovaAttentionBackend
    if arguments.arguments.get("attn_backend") not in (None, backend):
        raise ValueError("NOVA-KV conflicts with an explicitly selected attention backend")
    arguments.arguments["attn_backend"] = backend
    _ORIGINAL_INIT(*arguments.args, **arguments.kwargs)
    self.align_kv_cache_with_mamba = False


Attention.__init__ = nova_init
