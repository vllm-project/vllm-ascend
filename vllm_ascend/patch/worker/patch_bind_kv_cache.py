from typing import Any

from vllm_ascend.attention.dsa_v41 import DeepseekV41CacheLayer
from vllm_ascend.models.step5.sparse_attention import AscendStep5CSATailRing, AscendStep5SparseSummaryCacheLayer
from vllm_ascend.utils import vllm_version_is


def bind_kv_cache_to_layers(
    kv_caches: dict[str, Any],
    forward_context: dict[str, Any],
) -> None:
    """Ascend KV cache layer binding for vLLM (#53781).

    Upstream ``init_kv_cache`` routes binding through ``bind_kv_cache_to_layers``,
    which calls each layer's ``bind_kv_cache`` with the standardized single-tensor
    layout (vLLM #51718). Ascend materializes per-layer ``(k, v)`` tuples and
    Mamba state lists/tuples directly, so assign the raw allocation unless the
    layer explicitly unpacks its cache in ``bind_kv_cache``. HY4 Flash receives
    its packed cache as a one-element tuple and unpacks it in its own hook.
    """
    unpacking_layers: tuple[type[Any], ...] = (
        DeepseekV41CacheLayer,
        AscendStep5CSATailRing,
        AscendStep5SparseSummaryCacheLayer,
    )
    if not vllm_version_is("0.34.0"):
        from vllm_ascend.models.hy_v4_flash.attention import AscendHYV4FlashAttention

        unpacking_layers += (AscendHYV4FlashAttention,)
    for layer_name, kv_cache in kv_caches.items():
        layer = forward_context[layer_name]
        if isinstance(layer, unpacking_layers):
            layer.bind_kv_cache(kv_cache)
        else:
            layer.kv_cache = kv_cache
