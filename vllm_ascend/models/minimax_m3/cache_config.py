# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MiniMax M3 DSpark cache placement policy."""

import torch
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_ascend.attention.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.attention.kv_cache_interface import (
    AscendMiniMaxM3Int8CacheSpec,
    AscendSFAIndexerCacheSpec,
    KVCacheBackingLayout,
)


def get_dspark_backing_layout(specs: dict[str, KVCacheSpec]) -> KVCacheBackingLayout | None:
    """Pair draft windows with unquantized target layers in model order."""
    if {type(s) for s in specs.values()} != {
        FullAttentionSpec,
        AscendMiniMaxM3Int8CacheSpec,
        AscendSFAIndexerCacheSpec,
        SlidingWindowSpec,
    }:
        return None

    indexers = [s for s in specs.values() if isinstance(s, AscendSFAIndexerCacheSpec)]
    span = indexers[0].block_size
    if any(s.indexer_cp_size <= 1 or s.block_size != span for s in indexers):
        return None

    # C8 layers also inherit FullAttentionSpec but cannot back BF16 windows.
    owners = {name: s for name, s in specs.items() if type(s) is FullAttentionSpec}
    windows = [name for name, s in specs.items() if isinstance(s, SlidingWindowSpec)]
    if len(owners) < len(windows) or any(s.dtype != torch.bfloat16 or s.is_draft for s in owners.values()):
        return None
    return KVCacheBackingLayout(block_size=span, backing_layers=dict(zip(windows, owners)))
