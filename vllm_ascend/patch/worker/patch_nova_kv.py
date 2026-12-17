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


def _validate(config, options):
    if config.model_config.hf_text_config.model_type != "qwen3_5_text":
        raise ValueError("NOVA-KV currently supports Qwen3.5 dense text models")
    if options.capture_path:
        if config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("NOVA-KV capture requires pipeline parallel size 1")
        if config.parallel_config.data_parallel_size != 1:
            raise ValueError("NOVA-KV capture requires a single data-parallel replica")
        if config.parallel_config.tensor_parallel_size > config.model_config.hf_text_config.num_key_value_heads:
            raise ValueError("NOVA-KV capture requires unreplicated KV heads")
        if config.cache_config.enable_prefix_caching:
            raise ValueError("Disable prefix caching during NOVA-KV capture")
    elif config.scheduler_config.max_num_batched_tokens > MAX_PREFILL_TOKENS:
        raise ValueError(f"NOVA-KV requires max_num_batched_tokens <= {MAX_PREFILL_TOKENS}")
    spec = config.speculative_config
    if spec is not None:
        if options.capture_path or getattr(spec, "method", None) != "mtp":
            raise ValueError("NOVA-KV speculative decoding requires Qwen MTP and sink_tokens=recent_tokens=0")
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


@wraps(_ORIGINAL_INIT)
def nova_init(self, *args, **kwargs):
    config = get_current_vllm_config()
    raw_options = (config.additional_config or {}).get("nova_kv")
    if raw_options is None or is_draft_config_context():
        return _ORIGINAL_INIT(self, *args, **kwargs)
    options = NovaKVConfig(**raw_options)
    _validate(config, options)
    if options.artifact_path and not config.use_v2_model_runner:
        raise ValueError("NOVA-KV requires Model Runner V2")
    if options.artifact_path:
        if config.scheduler_config.max_num_seqs > MAX_DECODE_REQUESTS:
            raise ValueError(f"NOVA-KV requires max_num_seqs <= {MAX_DECODE_REQUESTS}")
        if config.model_config.max_model_len > MAX_CONTEXT_TOKENS:
            raise ValueError(f"NOVA-KV currently supports at most {MAX_CONTEXT_TOKENS} context tokens")
    if options.capture_path and config.compilation_config.cudagraph_mode.name != "NONE":
        raise ValueError("NOVA-KV calibration capture requires --enforce-eager")
    if options.artifact_path and config.compilation_config.cudagraph_mode.name not in ("NONE", "FULL_DECODE_ONLY"):
        raise ValueError("NOVA-KV requires cudagraph_mode NONE or FULL_DECODE_ONLY")
    if options.artifact_path and (
        config.scheduler_config.async_scheduling or config.parallel_config.pipeline_parallel_size != 1
    ):
        raise ValueError("NOVA-KV requires synchronous scheduling and pipeline parallel size 1")
    if options.capture_path:
        from vllm_ascend.quantization.methods.kv_cache.nova_kv.capture import NovaCapture

        _ORIGINAL_INIT(self, *args, **kwargs)
        capture = NovaCapture(self.layer_name, options)
        original_forward = self.impl.forward

        def capture_forward(layer, query, key, value, kv_cache, attn_metadata, **kw):
            result = original_forward(layer, query, key, value, kv_cache, attn_metadata, **kw)
            if attn_metadata is not None and key is not None and value is not None:
                count = attn_metadata.num_actual_tokens
                if count:
                    capture.add(query[:count], key[:count], value[:count], result[:count])
            return result

        self.impl.forward = capture_forward
        return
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
