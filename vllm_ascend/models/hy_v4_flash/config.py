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
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import INDEX_DIM

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, KVCacheSpec


@lru_cache
def has_cann_prefill_operators(*names: str) -> bool:
    try:
        from cann_ops_transformer import ops
    except ImportError:
        return False
    return all(hasattr(ops, name) for name in names)


def validate_kv_transfer(transfer: KVTransferConfig | None) -> None:
    """Allow layerwise pooling while keeping PD transfers in whole-page pull mode."""
    if transfer is None:
        return
    if transfer.kv_connector == "MultiConnector":
        connectors = [
            (child["kv_connector"], child.get("kv_connector_extra_config", {}).get("use_layerwise", False))
            for child in transfer.get_from_extra_config("connectors", [])
        ]
    else:
        connectors = [(transfer.kv_connector, transfer.get_from_extra_config("use_layerwise", False))]
    for name, layerwise in connectors:
        if name != "AscendStoreConnector" and (name != "MooncakeConnectorV2" or layerwise):
            raise ValueError("HY4 Flash requires MooncakeConnectorV2 in pull mode or AscendStoreConnector")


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
            if len({config.spec for config in layers.values()}) != 1:
                raise ValueError("HY4 packed cache layers in a group must have identical specs.")
            groups.append(KVCacheGroup.from_layers(layers))
    return groups


def get_hy4_kv_cache_bytes_per_block(vllm_config, kv_cache_groups) -> int | None:
    """Return the device bytes per block for HY4's overlaid pool and decode pages."""
    if not kv_cache_groups:
        return None
    groups = [(group, group.kv_cache_specs) for group in kv_cache_groups if not group.host_resident]
    if not groups or not all(is_hy4_packed_cache(spec) for _, layouts in groups for spec in layouts.values()):
        return None
    # HY4 overlays equally sized groups on one shared backing; the largest
    # group determines the physical page bytes per block.
    pool_bytes = max(sum(spec.page_size_bytes for spec in layouts.values()) for _, layouts in groups)
    return pool_bytes + _get_hy4_decode_index_bytes_per_block(vllm_config, groups)


def _get_hy4_decode_index_bytes_per_block(vllm_config, groups) -> int:
    """Return the per-block memory of decode-only index pages allocated off-pool."""
    layers = getattr(getattr(vllm_config, "compilation_config", None), "static_forward_context", None) or {}
    # Full-attention groups overlay by layer position, so two groups of six
    # full layers need six physical decode-page slots, not twelve.
    slots: dict[int, int] = {}
    for group, layouts in groups:
        block_size = group.block_size
        for position, name in enumerate(layouts):
            layer = layers.get(name)
            geometry = getattr(layer, "decode_index_cache_geometry", None)
            if geometry is None:
                continue
            resolved = geometry(block_size)
            if resolved is None:
                continue
            pages_dtype, ratio, scales_dtype = resolved
            page_bytes = block_size // ratio
            slot_bytes = page_bytes * INDEX_DIM * pages_dtype.itemsize
            if scales_dtype is not None:
                slot_bytes += page_bytes * scales_dtype.itemsize
            slots[position] = max(slots.get(position, 0), slot_bytes)
    return sum(slots.values())
