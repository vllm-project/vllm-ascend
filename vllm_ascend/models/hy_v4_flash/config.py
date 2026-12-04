# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment roles and packed KV-cache layout for HY4 Flash."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import gcd
from typing import TYPE_CHECKING

from vllm.triton_utils import HAS_TRITON

from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheSpec

    from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec


@lru_cache
def has_cann_prefill_operators(*names: str) -> bool:
    try:
        from cann_ops_transformer import ops
    except ImportError:
        return False
    return all(hasattr(ops, name) for name in names)


def uses_prefill_ops(vllm_config) -> bool:
    """Select the optimized operator family for dedicated Prefill instances."""
    transfer = vllm_config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_producer"


def is_decode_consumer(vllm_config) -> bool:
    """Whether this instance receives KV from a dedicated prefill service."""
    transfer = vllm_config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_consumer"


def uses_decode_fusions(vllm_config) -> bool:
    """Ascend 950 supports these fusions in both mixed and dedicated decode services."""
    return not uses_prefill_ops(vllm_config) and is_950()


def uses_eager_prefill_fusions(vllm_config) -> bool:
    """Check the deployment conditions shared by HY4's Prefill fusions."""
    return (
        uses_prefill_ops(vllm_config)
        and vllm_config.model_config.hf_text_config.model_type == "hy_v4_flash"
        and vllm_config.model_config.enforce_eager
        and vllm_config.speculative_config is None
        and HAS_TRITON
        and is_950()
    )


PACKED_CACHE_FORMAT = "hy4_packed"


def is_hy4_packed_cache(spec: KVCacheSpec) -> bool:
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec

    return isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) and spec.cache_dtype_str == PACKED_CACHE_FORMAT


def hy4_required_pages(spec: KVCacheSpec, prompt_tokens: int) -> range:
    """Logical pages for a handoff that may replay the final prompt token."""
    window = getattr(spec, "sliding_window", None)
    first_token = max(0, prompt_tokens - window) if window is not None else 0
    return range(first_token // spec.block_size, (prompt_tokens + spec.block_size - 1) // spec.block_size)


def hy4_transfer_layout(groups: Sequence[KVCacheGroupSpec | KVCacheGroup]) -> list[dict] | None:
    from vllm_ascend.core.kv_cache_compat import get_group_layout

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
    from vllm.v1.kv_cache_interface import KVCacheGroup, MLAAttentionSpec

    from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec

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


def hy4_packed_cache_regions(
    config: KVCacheConfig, specs: dict[str, KVCacheSpec]
) -> tuple[int, dict[str, tuple[int, int]]]:
    """Resolve per-layer byte views before the worker allocates the shared backing tensor."""
    from vllm_ascend.utils import get_kv_cache_tensor_layers

    descriptors = config.kv_cache_tensors
    sizes = {descriptor.size for descriptor in descriptors}
    if len(sizes) != 1:
        raise ValueError("HY4 packed KV cache requires one shared backing allocation.")
    size = sizes.pop()
    regions = {}
    for descriptor in descriptors:
        for index, name in enumerate(get_kv_cache_tensor_layers(descriptor)):
            if name not in specs or name in regions:
                raise ValueError(f"Unexpected or duplicate HY4 packed KV cache layer: {name}.")
            page_size = specs[name].page_size_bytes
            length = config.num_blocks * page_size
            start = descriptor.offset + index * descriptor.layer_stride
            if (
                descriptor.layer_stride != length
                or descriptor.block_stride != page_size
                or start < 0
                or start + length > size
            ):
                raise ValueError(f"Invalid HY4 packed KV cache descriptor for {name}.")
            regions[name] = (start, length)
    if regions.keys() != specs.keys():
        raise ValueError("HY4 packed KV cache descriptors must cover every layer.")
    return size, regions
