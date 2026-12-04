"""Mooncake adapter; native registration and session mechanics stay in this package."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_layerwise import (
    layerwise_topology_namespace,
    validate_pp_groups,
)

from ..naming import WireKeyBuilder
from .backend import MooncakeBackend

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from ...infrastructure.configuration import KVPoolConfig


def create_key_builder(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, config: KVPoolConfig) -> WireKeyBuilder:
    """Compile stable key parts once; runtime requests never reread configuration."""
    use_hybrid = config.use_hybrid or len(config.group_specs) > 1
    names, page_sizes = [], []
    if use_hybrid or config.pp_size > 1:
        for group in kv_cache_config.kv_cache_groups:
            names.append(tuple(sorted(group.layer_names)))
            spec = get_group_layout(group)
            specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
            page_sizes.append(tuple(sorted({item.block_size for item in specs})))
    namespace = ""
    if config.pp_size > 1:
        validate_pp_groups(kv_cache_config, vllm_config.parallel_config)
        namespace = layerwise_topology_namespace(vllm_config, kv_cache_config)
    if use_hybrid:
        groups = [(() if namespace else names, sizes) for names, sizes in zip(names, page_sizes, strict=True)]
        layout_identity = (namespace, config.tp_size, groups) if namespace else (config.tp_size, groups)
        layout = hashlib.sha256(json.dumps(layout_identity, sort_keys=True).encode()).hexdigest()
        prefixes = tuple(
            tuple(
                _hybrid_key_prefix(
                    config.model_name, layout, group, spec.block_size, stage if config.pp_size > 1 else None
                )
                for stage in range(config.pp_size)
            )
            for group, spec in enumerate(config.group_specs)
        )
    else:
        prefixes = (tuple(_block_key_prefix(config.model_name, namespace, stage) for stage in range(config.pp_size)),)
    return WireKeyBuilder(prefixes, tuple(f"@{head}" for head in range(config.tp_size)))


def _block_key_prefix(model_name: str, namespace: str, pp_rank: int) -> str:
    if namespace:
        return f"{model_name}@{namespace}@pp_rank:{pp_rank}@"
    if pp_rank:
        raise ValueError("Mooncake PP keys require a layout namespace")
    return f"{model_name}@"


def _hybrid_key_prefix(model: str, layout: str, group: int, block_size: int, pp_rank: int | None) -> str:
    stage = "" if pp_rank is None else f"@pp_rank:{pp_rank}"
    return f"{model}@mooncake_hybrid_v1:{layout}{stage}@group:{group}@block:{block_size}@"


__all__ = ["MooncakeBackend", "create_key_builder"]
