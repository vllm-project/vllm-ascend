from typing import Any

import torch
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.worker.utils import bind_kv_cache_to_layers as core_bind_kv_cache_to_layers


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Delegate page tensors and layers accepting component views to Core."""
    bindable = {}
    for name, cache in kv_caches.items():
        layer = forward_context[name]
        if getattr(layer, "binds_materialized_kv_cache", False) is True:
            bindable[name] = cache
        elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
            adapter(layer, cache)
        elif (
            isinstance(cache, torch.Tensor)
            and hasattr(layer, "bind_kv_cache")
            or getattr(type(layer), "bind_kv_cache", None) is AttentionLayerBase.bind_kv_cache
        ):
            bindable[name] = cache
        else:
            # Tensor-only hooks cannot unpack an already split tuple a second time.
            layer.kv_cache = cache
    if bindable:
        core_bind_kv_cache_to_layers(bindable, forward_context)
