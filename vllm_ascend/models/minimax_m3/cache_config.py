# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MiniMax M3 DSpark cache placement policy."""

import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheLayerConfig

from vllm_ascend.attention.kv_cache_interface import (
    AscendMiniMaxM3Int8CacheSpec,
    AscendSFAIndexerCacheSpec,
    KVCacheBackingLayout,
)


def get_dspark_backing_layout(layer_configs: dict[str, KVCacheLayerConfig]) -> KVCacheBackingLayout | None:
    """Pair draft windows with unquantized target layers in model order."""
    specs = {name: cfg.spec for name, cfg in layer_configs.items()}
    managers = {cfg.manager_cls for cfg in layer_configs.values()}
    spec_types = {type(s) for s in specs.values()}
    if not {AscendMiniMaxM3Int8CacheSpec, AscendSFAIndexerCacheSpec}.issubset(spec_types):
        return None
    if not {FullAttentionManager, SlidingWindowManager}.issubset(managers):
        return None

    indexers = [s for s in specs.values() if isinstance(s, AscendSFAIndexerCacheSpec)]
    span = indexers[0].block_size
    if any(s.indexer_cp_size <= 1 or s.block_size != span for s in indexers):
        return None

    # C8 layers also use FullAttentionManager but cannot back BF16 windows.
    owners = {
        name: s
        for name, s in specs.items()
        if layer_configs[name].manager_cls is FullAttentionManager
        and not isinstance(s, (AscendMiniMaxM3Int8CacheSpec, AscendSFAIndexerCacheSpec))
    }
    windows = [name for name, cfg in layer_configs.items() if cfg.manager_cls is SlidingWindowManager]
    if len(owners) < len(windows) or any(
        s.dtype != torch.bfloat16 or layer_configs[name].is_draft for name, s in owners.items()
    ):
        return None
    return KVCacheBackingLayout(block_size=span, backing_layers=dict(zip(windows, owners)))
