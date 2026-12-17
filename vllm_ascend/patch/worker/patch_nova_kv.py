# SPDX-License-Identifier: Apache-2.0
"""Select the opt-in NOVA backend before Attention constructs its implementation."""

import inspect
from functools import wraps

from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.attention.attention import Attention

from vllm_ascend.ascend_config import NovaKVConfig, is_draft_config_context
from vllm_ascend.quantization.methods.kv_cache.nova_kv.config import validate_nova_kv

_ORIGINAL_INIT = Attention.__init__
_INIT_SIGNATURE = inspect.signature(_ORIGINAL_INIT)


@wraps(_ORIGINAL_INIT)
def nova_init(self, *args, **kwargs):
    config = get_current_vllm_config()
    raw_options = (config.additional_config or {}).get("nova_kv")
    if raw_options is None or is_draft_config_context():
        return _ORIGINAL_INIT(self, *args, **kwargs)
    NovaKVConfig(**raw_options)
    validate_nova_kv(config)
    arguments = _INIT_SIGNATURE.bind(self, *args, **kwargs)
    if arguments.arguments.get("logits_soft_cap") not in (None, 0):
        raise ValueError("NOVA-KV does not support attention logits soft capping")
    head_size_v = arguments.arguments.get("head_size_v")
    if head_size_v is not None and head_size_v != arguments.arguments["head_size"]:
        raise ValueError("NOVA-KV requires equal key and value head dimensions")
    from vllm_ascend.attention.attention_nova_kv import NovaKVAttentionBackend

    backend = NovaKVAttentionBackend
    if arguments.arguments.get("attn_backend") not in (None, backend):
        raise ValueError("NOVA-KV conflicts with an explicitly selected attention backend")
    arguments.arguments["attn_backend"] = backend
    _ORIGINAL_INIT(*arguments.args, **arguments.kwargs)
    self.align_kv_cache_with_mamba = False


Attention.__init__ = nova_init
