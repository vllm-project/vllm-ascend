# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Mooncake layerwise wire keys and layout-identity helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from copy import copy
from typing import Any

from vllm.config.utils import hash_config
from vllm.v1.core.kv_cache_utils import is_mamba_prefix_caching_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import layerwise_cp_layout_digest


def make_block_key(
    model_name: str, block_hash_or_tail: str, head_or_tp_rank: int, *, namespace: str = "", pp_rank: int = 0
) -> str:
    """One object per stage-local layer stack; retain the PP=1 protocol."""
    if namespace:
        return f"{model_name}@{namespace}@pp_rank:{pp_rank}@{block_hash_or_tail}@{head_or_tp_rank}"
    if pp_rank:
        raise ValueError("Mooncake PP keys require a layout namespace")
    return f"{model_name}@{block_hash_or_tail}@{head_or_tp_rank}"


def stacked_cp_layout_namespace(vllm_config: Any, kv_cache_config: KVCacheConfig, block_sizes: list[int]) -> str:
    digest = layerwise_cp_layout_digest(vllm_config, kv_cache_config, block_sizes)
    return f"mooncake-cp-v1:{digest}"


def layerwise_topology_namespace(vllm_config: Any, kv_cache_config: KVCacheConfig) -> str:
    """Isolate stage-local objects by the actual partition and model/cache config.

    Use vLLM's partition API, including VLLM_PP_LAYER_PARTITION, rather than
    assuming equal stage sizes. No worker-local layer membership enters this
    hash: the scheduler and every stage must derive the same namespace.
    """
    parallel = vllm_config.parallel_config
    kvpp_size = KVPPConfig.from_vllm_config(vllm_config).size if getattr(vllm_config, "additional_config", None) else 1
    kvpp_namespace = (
        f"kvpp-tp{parallel.tensor_parallel_size}-pcp{parallel.prefill_context_parallel_size}" if kvpp_size > 1 else ""
    )
    if parallel.pipeline_parallel_size == 1:
        # Owner-only objects have different sizes and layer offsets from the
        # ordinary replicated layout, even with the same model and TP size.
        return kvpp_namespace
    model = vllm_config.model_config
    partitions = []
    previous_end = 0
    stage_stride = parallel.tensor_parallel_size * parallel.prefill_context_parallel_size
    for stage in range(parallel.pipeline_parallel_size):
        stage_config = copy(parallel)
        stage_config.rank = stage * stage_stride
        start, end = model.get_layers_start_end_indices(stage_config)
        if start != previous_end or end <= start:
            raise ValueError("Mooncake PP requires contiguous, nonempty model layer partitions")
        partitions.append((start, end))
        previous_end = end
    if previous_end != model.get_total_num_hidden_layers():
        raise ValueError("Mooncake PP partitions must cover every model layer")
    # EngineCore rewrites its CacheConfig.block_size to the minimum group
    # block size after spawning workers. Workers still hold the CLI value
    # (e.g. 32 while a DSV4 state group uses 2). Hashing either the raw value
    # or CacheConfig.compute_hash() would split lookup and PUT namespaces.
    # Normalize a copy from the resolved groups shared by both roles; never
    # change the worker's config, which model/cache code still needs.
    cache = copy(vllm_config.cache_config)
    if kv_cache_config.kv_cache_groups:
        cache.block_size = min(
            size for group in kv_cache_config.kv_cache_groups for size in group_block_size_signature(group)
        )
    # With KV transfer and no local APC, the worker platform rewrites
    # mamba_block_size to the resolved block size after EngineCore has already
    # hashed max_model_len. Normalize it like block_size, or the PP lookup and
    # PUT namespaces split.
    if (
        hasattr(cache, "mamba_block_size")
        and not getattr(cache, "enable_prefix_caching", True)
        and getattr(cache, "mamba_cache_mode", None) == "align"
    ):
        cache.mamba_block_size = cache.block_size
    speculative = vllm_config.speculative_config
    # Normalized config copies must not use the object-identity hash cache.
    model_hash = hash_config(model)
    cache_hash = hash_config(cache)
    speculative_hash = hash_config(speculative) if speculative is not None else None
    identity: tuple[Any, ...] = (
        parallel.tensor_parallel_size,
        partitions,
        model_hash,
        cache_hash,
        cache.cache_dtype,
        cache.block_size,
        speculative_hash,
    )
    if kvpp_namespace:
        identity += (kvpp_namespace,)
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return f"mooncake_pp_v4:{digest}"


def get_pp_group_owner_stages(kv_cache_config: KVCacheConfig, pp_size: int) -> dict[int, tuple[int, ...]]:
    """Resolve the same group owners on the scheduler and every PP worker."""
    if pp_size == 1:
        return {}

    owners: dict[int, list[int]] = {}
    for stage_id, stage in enumerate(kv_cache_config.pipeline_stages):
        for group_id, group in enumerate(kv_cache_config.stage_groups(stage.layers)):
            if group.layer_names:
                owners.setdefault(group_id, []).append(stage_id)
    return {group_id: tuple(stages) for group_id, stages in owners.items()}


def validate_pp_groups(
    kv_cache_config: KVCacheConfig,
    parallel_config: Any,
    owner_stages: dict[int, tuple[int, ...]] | None = None,
) -> None:
    """Fail closed when an empty projected group has no known PP owner."""
    if parallel_config.pipeline_parallel_size == 1:
        return
    owned = {group_id for group_id, stages in (owner_stages or {}).items() if stages}
    empty = [
        index
        for index, group in enumerate(kv_cache_config.kv_cache_groups)
        if not group.layer_names and index not in owned
    ]
    if empty:
        raise ValueError(
            f"Mooncake layerwise PP has empty cache groups without a known PP owner: {empty}. "
            "Use a partition covering all groups, provide group ownership metadata, or disable layerwise pooling."
        )


def replicated_window_groups(config: Any, plan: KVCacheConfig, spans: list[int]) -> frozenset[int]:
    """Recognize a resident prefill layout with one main group and overlaid windows."""
    groups = getattr(plan, "kv_cache_groups", ())
    if len(groups) < 2 or len(groups) != len(spans):
        return frozenset()
    main = groups[0]
    sources = getattr(main, "source_layers", None)
    if not isinstance(sources, dict) or not sources:
        return frozenset()
    parallel = config.parallel_config
    transfer = config.kv_transfer_config
    # Overlaid windows inherit the source spec. Never reinterpret a DCP shard as a replica.
    if (
        transfer.kv_role != "kv_producer"
        or transfer.kv_connector_extra_config.get("layerwise_num_shared_buffers") is not None
        or parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or any(span != main.block_size for span in spans)
    ):
        return frozenset()
    for group in groups[1:]:
        if not issubclass(group.manager_cls, SlidingWindowManager) or not group.layer_names:
            return frozenset()
        if any(sources.get(name) not in main.kv_cache_specs for name in group.layer_names):
            return frozenset()
    return frozenset(range(1, len(groups)))


def validate_dcp_groups(kv_cache_config: KVCacheConfig) -> None:
    """Reject cache groups that cannot be sharded across DCP ranks."""
    groups: Sequence[KVCacheGroup] = kv_cache_config.kv_cache_groups
    if not groups:
        return None
    group_block_sizes: list[int] = []
    for group in groups:
        if issubclass(group.manager_cls, SlidingWindowManager):
            raise ValueError("Mooncake layerwise DCP does not support sliding-window cache groups.")
        if is_mamba_prefix_caching_group(group):
            raise ValueError("Mooncake layerwise DCP does not support recurrent/align-state cache groups.")
        if not group.dcp_sharded:
            raise ValueError(
                "Mooncake layerwise DCP requires every cache group to be DCP-sharded; "
                f"found {group.manager_cls.__name__}."
            )
        if not group.prefix_cacheable:
            continue
        group_block_sizes.append(int(group.block_size))
    if not group_block_sizes:
        return None
    smallest_block_size = min(group_block_sizes)
    if any(size % smallest_block_size for size in group_block_sizes):
        raise ValueError(
            "Mooncake layerwise DCP requires every cacheable block size to be a multiple "
            f"of the smallest block size ({smallest_block_size}); got {sorted(set(group_block_sizes))}."
        )


def group_block_size_signature(group: KVCacheGroup) -> tuple[int, ...]:
    """Per-group page size signature, independent of per-layer spec details."""
    return (int(group.block_size),)


def hybrid_layout_id(kv_cache_config: KVCacheConfig, tp_size: int = 1, *, namespace: str = "") -> str:
    """Namespace every pool key, and must agree across processes.

    Only representation-independent fields participate so scheduler and worker
    processes always derive the same key space even when per-stage layer
    membership differs under PP.

    Without PP, layer membership, group order and page sizes are identical in
    both representations. With PP, membership is stage-local: use the shared
    model/config/partition namespace plus the globally ordered page signatures.
    """
    groups = []
    for group in kv_cache_config.kv_cache_groups:
        # PP projects global groups onto each stage. The model/partition hash
        # supplies the global identity; local membership must not split it.
        groups.append(([] if namespace else sorted(group.layer_names), group_block_size_signature(group)))
    # No default= fallback on purpose: anything non-serializable here would have
    # to come from a repr that can differ per process, which is exactly the bug
    # this hash must never reacquire. Fail loudly instead.
    identity = (namespace, tp_size, groups) if namespace else (tp_size, groups)
    encoded = json.dumps(identity, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def hybrid_block_key(
    model: str, layout: str, group: int, block_size: int, block_hash: str, head: int, *, pp_rank: int | None = None
) -> str:
    stage = "" if pp_rank is None else f"@pp_rank:{pp_rank}"
    return f"{model}@mooncake_hybrid_v1:{layout}{stage}@group:{group}@block:{block_size}@{block_hash}@{head}"
