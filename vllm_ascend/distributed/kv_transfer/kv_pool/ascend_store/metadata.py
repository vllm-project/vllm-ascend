from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
)

from vllm_ascend.core.kv_cache_compat import (
    UniformTypeKVCacheSpecs,
    get_group_layout,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.compat import (
    _get_group_spec_ratios as _get_group_spec_ratios,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.compat import (
    _get_layer_compress_ratio as _get_layer_compress_ratio,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.compat import (
    infer_cache_family_from_ratio,
    infer_cacheable_group_ids,
    infer_group_cache_families,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.contract import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    LoadSpec,
    StoreLookupResult,
    TailKeyBoundary,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.keys import (
    KeyMetadata,
    PoolKey,
    block_hash_to_bytes,
    block_hash_to_str,
    get_block_hashes,
    normalize_block_ids_by_group,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.keys import (
    _LazyGroupedBlockHashList as _LazyGroupedBlockHashList,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.state import (
    ChunkedTokenDatabase,
    ReqMeta,
    RequestTracker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.topology import (
    TPMismatchInfo,
    get_engine_transfer_config,
    get_group_block_size,
    get_group_cache_family,
    infer_cache_transfer_granularity,
    infer_dcp_mismatch_info,
    infer_tp_mismatch_info,
    is_kv_save_role,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.topology import (
    _as_positive_int as _as_positive_int,
)

__all__ = [
    "AscendConnectorMetadata",
    "AscendStoreKVConnectorWorkerMetadata",
    "BoundaryPut",
    "ChunkedTokenDatabase",
    "KeyMetadata",
    "LoadSpec",
    "PoolKey",
    "ReqMeta",
    "RequestTracker",
    "StoreLookupResult",
    "TPMismatchInfo",
    "TailKeyBoundary",
    "block_hash_to_bytes",
    "block_hash_to_str",
    "get_block_hashes",
    "get_engine_transfer_config",
    "get_group_block_size",
    "get_group_cache_family",
    "get_sharded_mamba_group_ids",
    "infer_cache_family_from_ratio",
    "infer_cache_transfer_granularity",
    "infer_cacheable_group_ids",
    "infer_dcp_mismatch_info",
    "infer_group_block_sizes",
    "infer_group_cache_families",
    "infer_tp_mismatch_info",
    "is_kv_save_role",
    "normalize_block_ids_by_group",
    "uses_hybrid_kv_cache",
]


def infer_group_block_sizes(
    cache_block_size: int,
    kv_cache_groups: Sequence[Any] | None,
    *,
    dcp_size: int = 1,
) -> list[int]:
    """Resolve token spans using the same sharding rule as Core's managers."""
    if not kv_cache_groups:
        return [cache_block_size * dcp_size]

    block_sizes: list[int] = []
    for group in kv_cache_groups:
        spec = get_group_layout(group)
        if isinstance(spec, UniformTypeKVCacheSpecs):
            spec = next(iter(spec.kv_cache_specs.values()))
        # Mamba is head-sharded, not token-sharded. Older vLLM specs do not
        # declare dcp_sharded; preserve their attention behavior explicitly.
        token_sharded = not isinstance(spec, MambaSpec) and getattr(spec, "dcp_sharded", True)
        block_sizes.append(spec.block_size * (dcp_size if token_sharded else 1))
    return block_sizes


def get_sharded_mamba_group_ids(kv_cache_config: KVCacheConfig | None) -> set[int]:
    """Return IDs of Mamba cache groups whose states are not TP-replicated."""
    if kv_cache_config is None:
        return set()
    group_ids: set[int] = set()
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        for name in group.layer_names:
            spec = get_group_layout(group)
            if isinstance(spec, UniformTypeKVCacheSpecs):
                spec = spec.kv_cache_specs[name]
            if not isinstance(spec, MambaSpec):
                continue
            tp_replicated = getattr(spec, "tp_replicated", False)
            if not tp_replicated:
                group_ids.add(group_id)
    return group_ids
