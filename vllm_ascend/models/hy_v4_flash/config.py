# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deployment roles and packed KV-cache layout for HY4 Flash."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import gcd
from typing import TYPE_CHECKING

from vllm.triton_utils import HAS_TRITON
from vllm.v1.core.kv_cache_planning import _group_layers_by_spec, _pool_bytes_per_block
from vllm.v1.kv_cache_interface import HiddenStateCacheSpec, MLAAttentionSpec

from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.kv_cache_policy import KVCacheLayoutPolicy
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import INDEX_DIM

if TYPE_CHECKING:
    import torch
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, KVCacheSpec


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
class PackedAttentionSpec(MLAAttentionSpec):
    # Report off-pool pages to EngineCore without changing the main page stride.
    decode_index_geometry: tuple[torch.dtype, int, torch.dtype | None] | None = None


@dataclass(frozen=True, kw_only=True)
class DecodeHiddenStateSpec(HiddenStateCacheSpec):
    decode_index_geometry: tuple[torch.dtype, int, torch.dtype | None]


@dataclass(frozen=True, kw_only=True)
class PackedSlidingWindowSpec(PackedAttentionSpec):
    """Keep native MLA storage and the window tags read by legacy PD consumers."""

    sliding_window: int
    extra_retained_tokens: int = 0
    bounded_replay: bool = False
    is_draft: bool = field(default=False, compare=False)


def is_hy4_packed_cache(spec: KVCacheSpec) -> bool:
    return isinstance(spec, MLAAttentionSpec) and spec.cache_dtype_str == PACKED_CACHE_FORMAT


def group_hy4_packed_cache(configs: dict[str, KVCacheLayerConfig], *, interleave: bool = False) -> list[KVCacheGroup]:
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
    # Mooncake matches layers by name, so groups need not be contiguous. When
    # Core filters these global groups onto PP stages, interleaving the names
    # makes every stage contribute equally to each group instead of
    # concentrating whole contiguous groups on one stage. Keep full-attention
    # groups first.
    group_size = gcd(len(full), len(sliding))
    groups = []
    for names in (full, sliding):
        if interleave:
            num_groups = len(names) // group_size
            layer_groups = (names[index::num_groups] for index in range(num_groups))
        else:
            layer_groups = (names[start : start + group_size] for start in range(0, len(names), group_size))
        for group_layers in layer_groups:
            layers = {name: configs[name] for name in group_layers}
            # Core compares the full spec across workers. Within this group
            # only the main pages need to be physically interchangeable.
            main_pages = {
                replace(layer.spec, decode_index_geometry=None)
                if isinstance(layer.spec, PackedAttentionSpec)
                else layer.spec
                for layer in layers.values()
            }
            if len(main_pages) != 1:
                raise ValueError("HY4 packed cache layers in a group must have identical main pages.")
            groups.append(KVCacheGroup.from_layers(layers))
    return groups


def get_hy4_kv_cache_bytes_per_block(vllm_config, kv_cache_groups) -> int | None:
    """Return the device bytes per block for HY4's overlaid pool and decode pages."""
    if not kv_cache_groups:
        return None
    groups = [group for group in kv_cache_groups if not group.host_resident]
    if not groups or not all(
        is_hy4_packed_cache(spec) or isinstance(spec, HiddenStateCacheSpec)
        for group in groups
        for spec in group.kv_cache_specs.values()
    ):
        return None
    extra = _get_hy4_decode_index_bytes_per_block(groups)
    if not extra:
        # Let Core probe the actual single-backing placement.
        return None
    # Core accounts for layout-specific stride alignment. Only decode index
    # pages allocated outside the backing are specific to this backend.
    return _pool_bytes_per_block(vllm_config, kv_cache_groups) + extra


def _get_hy4_decode_index_bytes_per_block(groups) -> int:
    """Groups overlay by position. Worker allocations also distinguish index geometry."""
    slots = set()
    total = 0
    for group in groups:
        # Core packs equal specs together (A, B, A becomes A, A, B).
        # Count aliases by physical slot after PP projection, not input order.
        ordered_specs = (spec for spec, names in _group_layers_by_spec(group).items() for _ in names)
        for position, spec in enumerate(ordered_specs):
            geometry = getattr(spec, "decode_index_geometry", None)
            if geometry is None:
                continue
            key = (position, spec.block_size, spec.head_size, spec.dtype, geometry)
            if key in slots:
                continue
            slots.add(key)
            pages_dtype, ratio, scales_dtype = geometry
            scale_bytes = scales_dtype.itemsize if scales_dtype is not None else 0
            total += (group.block_size // ratio) * (INDEX_DIM * pages_dtype.itemsize + scale_bytes)
    return total


def kv_cache_policy() -> KVCacheLayoutPolicy:
    return KVCacheLayoutPolicy(name="hy_v4_flash", pool_bytes_per_block=get_hy4_kv_cache_bytes_per_block)
