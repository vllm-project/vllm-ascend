# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MiniMax M3 DSpark cache placement policy."""

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, MLAAttentionSpec

from vllm_ascend.core.kv_cache_interface import (
    AscendMiniMaxM3Int8CacheSpec,
    AscendPackedAttentionSpec,
    AscendSFAIndexerCacheSpec,
    KVCacheBackingLayout,
)


def get_dspark_backing_layout(layer_configs: dict[str, KVCacheLayerConfig]) -> KVCacheBackingLayout | None:
    """Pair draft windows with unquantized target layers in model order."""
    indexers: list[AscendSFAIndexerCacheSpec] = []
    owners: dict[str, tuple[AttentionSpec, bool]] = {}
    windows: list[str] = []
    seen_roles: set[str] = set()
    for name, lc in layer_configs.items():
        spec = lc.spec
        if isinstance(spec, AscendMiniMaxM3Int8CacheSpec):
            seen_roles.add("int8")
        elif isinstance(spec, AscendSFAIndexerCacheSpec):
            seen_roles.add("indexer")
            indexers.append(spec)
        elif isinstance(spec, AttentionSpec) and not isinstance(spec, (AscendPackedAttentionSpec, MLAAttentionSpec)):
            if lc.manager_cls is FullAttentionManager:
                seen_roles.add("full")
                owners[name] = (spec, lc.is_draft)
            elif isinstance(lc.manager_config.params, SlidingWindowManager.Params):
                seen_roles.add("window")
                windows.append(name)
            else:
                return None
        else:
            return None

    if seen_roles != {"full", "int8", "indexer", "window"}:
        return None

    span = indexers[0].block_size
    if any(s.indexer_cp_size <= 1 or s.block_size != span for s in indexers):
        return None

    if len(owners) < len(windows) or any(
        spec.dtype != torch.bfloat16 or is_draft for spec, is_draft in owners.values()
    ):
        return None
    return KVCacheBackingLayout(block_size=span, backing_layers=dict(zip(windows, owners)))
