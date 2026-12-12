# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment roles and packed KV-cache layout for HY4 Flash."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from typing import TYPE_CHECKING

from vllm.triton_utils import HAS_TRITON
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec
from vllm_ascend.device.device_config import is_950

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheSpec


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


@dataclass(frozen=True, kw_only=True)
class PackedSlidingWindowSpec(MLAAttentionSpec, SlidingWindowSpec):
    """Keep native MLA storage and the window tags read by legacy PD consumers."""


def is_hy4_packed_cache(spec: KVCacheSpec) -> bool:
    from vllm_ascend.core.kv_cache_compat import SlidingWindowMLASpec

    return isinstance(spec, (MLAAttentionSpec, SlidingWindowMLASpec)) and spec.cache_dtype_str == PACKED_CACHE_FORMAT


def group_hy4_packed_cache(configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import KVCacheGroup

    if not configs or not all(is_hy4_packed_cache(config.spec) for config in configs.values()):
        raise ValueError("HY4 packed cache grouping requires packed attention layers.")
    if len({config.spec.page_size_bytes for config in configs.values()}) != 1:
        raise ValueError("HY4 packed cache groups require equal physical page sizes.")
    full = [name for name, config in configs.items() if config.manager_cls is FullAttentionManager]
    sliding = [name for name, config in configs.items() if config.manager_cls is SlidingWindowManager]
    if len(full) + len(sliding) != len(configs):
        raise ValueError("HY4 packed cache requires full or sliding attention managers.")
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


def validate_packed_cache_layout(config: KVCacheConfig, specs: dict[str, KVCacheSpec]) -> None:
    """C8 kernels and Mooncake require one contiguous region per layer."""
    sizes = {descriptor.size for descriptor in config.kv_cache_tensors}
    if len(sizes) != 1:
        raise ValueError("HY4 packed KV cache requires one shared backing allocation.")
    seen: set[str] = set()
    for tensor in config.kv_cache_tensors:
        names = set(tensor.layers)
        if not names or len(names) != len(tensor.layers) or names & seen or not names <= specs.keys():
            raise ValueError("Unexpected or duplicate HY4 packed KV cache layer.")
        pages = {specs[name].page_size_bytes for name in tensor.layers}
        if (
            pages != {tensor.block_stride}
            or tensor.layer_stride != config.num_blocks * tensor.block_stride
            or tensor.offset < 0
            or tensor.offset + len(tensor.layers) * tensor.layer_stride > tensor.size
        ):
            raise ValueError("Invalid HY4 packed KV cache descriptor.")
        seen.update(names)
    if seen != specs.keys():
        raise ValueError("HY4 packed KV cache descriptors must cover every layer.")
