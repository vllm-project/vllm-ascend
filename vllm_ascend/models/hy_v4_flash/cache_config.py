# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""The HY4 packed KV row is shared by the full and sliding attention layers."""

from __future__ import annotations

from collections.abc import Sequence
from math import gcd
from typing import TYPE_CHECKING

from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec, SlidingWindowMLASpec, get_group_layout

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig

PACKED_CACHE_FORMAT = "hy4_packed"


def is_hy4_packed_cache(spec: KVCacheSpec) -> bool:
    return isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) and spec.cache_dtype_str == PACKED_CACHE_FORMAT


def hy4_required_pages(spec: KVCacheSpec, prompt_tokens: int) -> range:
    """Logical pages for a handoff that may replay the final prompt token."""
    window = getattr(spec, "sliding_window", None)
    first_token = max(0, prompt_tokens - window) if window is not None else 0
    return range(first_token // spec.block_size, (prompt_tokens + spec.block_size - 1) // spec.block_size)


def hy4_transfer_layout(groups: Sequence[KVCacheGroupSpec | KVCacheGroup]) -> list[dict] | None:
    layout = []
    for group in groups:
        spec = get_group_layout(group)
        if not is_hy4_packed_cache(spec):
            return None
        layout.append(
            {
                "layers": list(group.layer_names),
                "block_size": spec.block_size,
                "page_bytes": spec.page_size_bytes,
                "dtype": str(spec.dtype),
                "window": getattr(spec, "sliding_window", None),
            }
        )
    return layout or None


def group_hy4_packed_cache(configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    from vllm.v1.kv_cache_interface import KVCacheGroup

    if len({config.spec.page_size_bytes for config in configs.values()}) != 1:
        raise ValueError("HY4 packed cache groups require equal physical page sizes.")
    full = [name for name, config in configs.items() if isinstance(config.spec, MLAAttentionSpec)]
    sliding = [name for name, config in configs.items() if isinstance(config.spec, SlidingWindowMLASpec)]
    # Mooncake uses these group indices across P/D and PP. Keep contiguous
    # equally sized groups, with full-attention layers before sliding layers.
    group_size = gcd(len(full), len(sliding))
    groups = []
    for names in (full, sliding):
        for start in range(0, len(names), group_size):
            layers = {name: configs[name] for name in names[start : start + group_size]}
            if len({config.spec for config in layers.values()}) != 1:
                raise ValueError("HY4 packed cache layers in a group must have identical specs.")
            groups.append(KVCacheGroup.from_layers(layers))
    return groups
