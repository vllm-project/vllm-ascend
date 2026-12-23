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
from vllm_ascend.core.kv_cache_interface import PACKED_MLA_CACHE_FORMAT, is_packed_mla_spec
from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import INDEX_DIM

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, KVCacheSpec


@lru_cache
def has_cann_prefill_operators(*names: str) -> bool:
    try:
        from cann_ops_transformer import ops
    except ImportError:
        return False
    return all(hasattr(ops, name) for name in names)


def _connector_options(extra) -> dict:
    if extra is None:
        return {}
    if not isinstance(extra, dict):
        raise ValueError("HY4 Flash requires kv_connector_extra_config to be a dictionary")
    if extra.get("use_layerwise"):
        raise ValueError("HY4 Flash requires non-layerwise KV transfer")
    return extra


def _parse_multi_connector(extra: dict) -> tuple[str, dict]:
    """Resolve the dedicated PD role and store options regardless of child order."""
    children = extra.get("connectors")
    message = "HY4 Flash MultiConnector requires one MooncakeConnectorV2 and one AscendStoreConnector"
    if not isinstance(children, list) or len(children) != 2:
        raise ValueError(message)
    role = None
    store = None
    for child in children:
        if not isinstance(child, dict):
            raise ValueError(message)
        options = _connector_options(child.get("kv_connector_extra_config"))
        if child.get("kv_connector") == "MooncakeConnectorV2":
            role = child.get("kv_role")
            if role not in ("kv_producer", "kv_consumer"):
                raise ValueError("HY4 Flash requires an explicit PD role on the MooncakeConnectorV2 child")
        elif child.get("kv_connector") == "AscendStoreConnector":
            store = options
    if role is None or store is None:
        raise ValueError(message)
    return role, store


def validate_kv_transfer(transfer, *, disable_hybrid_kv_cache_manager: bool | None = None) -> None:
    """Only whole packed pages can be transferred, including the IndexPool stripes."""
    if transfer is None:
        return
    extra = _connector_options(getattr(transfer, "kv_connector_extra_config", None))
    if transfer.kv_connector == "MultiConnector":
        _, extra = _parse_multi_connector(extra)
    elif transfer.kv_connector == "MooncakeConnectorV2":
        return
    elif transfer.kv_connector != "AscendStoreConnector":
        raise ValueError("HY4 Flash requires MooncakeConnectorV2 in pull mode or AscendStoreConnector")
    # Without HMA the model advertises a single hidden-state cache, losing
    # the packed page and sliding-window specs required by shared transfer.
    if disable_hybrid_kv_cache_manager:
        raise ValueError("HY4 Flash AscendStoreConnector requires disable_hybrid_kv_cache_manager=False")
    if extra.get("discard_partial_chunks", True) is not True:
        raise ValueError("HY4 Flash requires discard_partial_chunks=true to transfer complete packed pages")


def pd_role(config) -> str | None:
    """Store read/write permissions do not make a mixed engine a dedicated P or D worker."""
    transfer = config.kv_transfer_config
    if transfer is None or getattr(transfer, "kv_connector", None) == "AscendStoreConnector":
        return None
    if getattr(transfer, "kv_connector", None) == "MultiConnector":
        extra = _connector_options(getattr(transfer, "kv_connector_extra_config", None))
        role, _ = _parse_multi_connector(extra)
        return role
    return transfer.kv_role


def uses_consistent_prefix_prefill(config) -> bool:
    """Match long-prefill numerics for short APC suffixes on 950 TP4/TP8 FP8 paths."""
    if getattr(getattr(config, "cache_config", None), "enable_prefix_caching", False) is not True:
        return False
    model = config.model_config
    parallel = config.parallel_config
    return (
        model.hf_text_config.model_type == "hy_v4_flash"
        and model.quantization == "fp8"
        and parallel.tensor_parallel_size in (4, 8)
        and parallel.data_parallel_size == 1
        and parallel.enable_expert_parallel
        and model.hf_text_config.num_experts_per_tok >= parallel.tensor_parallel_size
        and pd_role(config) is None
        and is_950()
    )


def uses_prefill_ops(vllm_config) -> bool:
    """Select the optimized operator family for dedicated Prefill instances."""
    return pd_role(vllm_config) == "kv_producer"


def is_decode_consumer(vllm_config) -> bool:
    """Whether this instance receives KV from a dedicated prefill service."""
    return pd_role(vllm_config) == "kv_consumer"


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


PACKED_CACHE_FORMAT = PACKED_MLA_CACHE_FORMAT


@dataclass(frozen=True, kw_only=True)
class PackedSlidingWindowSpec(MLAAttentionSpec, SlidingWindowSpec):
    """Keep native MLA storage and the window tags read by legacy PD consumers."""


def is_hy4_packed_cache(spec: KVCacheSpec) -> bool:
    return is_packed_mla_spec(spec)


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
