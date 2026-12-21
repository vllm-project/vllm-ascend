from typing import Any

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.utils import supports_triton


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Ascend KV cache layer binding for vLLM (#53781).

    Upstream ``init_kv_cache`` routes binding through ``bind_kv_cache_to_layers``,
    which calls each layer's ``bind_kv_cache`` with the standardized single-tensor
    layout (vLLM #51718). Ascend materializes per-layer ``(k, v)`` tuples and
    Mamba state lists/tuples directly. Known unpackers and opted-in layers
    receive these views through their hooks; other layers can register a
    ``kv_cache_adapter`` for extra setup without replacing their upstream hook.
    """
    unpacking_layers: tuple[type[Any], ...] = (DeepseekV41CacheLayer,)
    if supports_triton():
        # These model modules import Triton. Keep ordinary cache binding available
        # in workers that cannot load those implementations, including 310P.
        from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention
        from vllm_ascend.models.step5.sparse_attention import AscendStep5CSATailRing, AscendStep5SparseSummaryCacheLayer

        unpacking_layers += (AscendStep5CSATailRing, AscendStep5SparseSummaryCacheLayer, AscendHYV4FlashAttention)
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if isinstance(layer, unpacking_layers) or getattr(layer, "binds_materialized_kv_cache", False) is True:
            layer.bind_kv_cache(kv_cache)
        elif (adapter := getattr(layer, "kv_cache_adapter", None)) is not None:
            adapter(layer, kv_cache)
        else:
            layer.kv_cache = kv_cache
