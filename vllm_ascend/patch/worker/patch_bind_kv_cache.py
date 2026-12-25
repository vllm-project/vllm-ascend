from typing import Any

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention
from vllm_ascend.models.step5.sparse_attention import AscendStep5CSATailRing, AscendStep5SparseSummaryCacheLayer


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Ascend KV cache layer binding for vLLM (#53781).

    Upstream ``init_kv_cache`` routes binding through ``bind_kv_cache_to_layers``,
    which calls each layer's ``bind_kv_cache`` with the standardized single-tensor
    layout (vLLM #51718). Ascend materializes per-layer ``(k, v)`` tuples and
    Mamba state lists/tuples directly. Known unpackers (including HY4 Flash
    with its one-element tuple) and opted-in layers receive these views through
    their hooks. A layer can register a ``kv_cache_adapter`` for extra setup
    without replacing its upstream hook.

    ``NPUPlatform.bind_kv_cache_to_layers`` routes the upstream platform hook
    to this helper; older vLLM releases reach it through the
    ``patch_attn_utils`` rebind instead.
    """
    unpacking_layers: tuple[type[Any], ...] = (
        DeepseekV41CacheLayer,
        AscendStep5CSATailRing,
        AscendStep5SparseSummaryCacheLayer,
        AscendHYV4FlashAttention,
    )
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if isinstance(layer, unpacking_layers) or getattr(layer, "binds_materialized_kv_cache", False) is True:
            layer.bind_kv_cache(kv_cache)
        elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
            adapter(layer, kv_cache)
        else:
            layer.kv_cache = kv_cache
