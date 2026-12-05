# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Mooncake layerwise wire keys and layout-identity helpers."""

from __future__ import annotations

import hashlib
import json
from copy import copy
from typing import Any

from vllm.config.utils import hash_config
from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec, UniformTypeKVCacheSpecs, get_group_layout
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable


def make_block_key(
    model_name: str, block_hash_or_tail: str, head_or_tp_rank: int, *, namespace: str = "", pp_rank: int = 0
) -> str:
    """One object per stage-local layer stack; retain the PP=1 protocol."""
    if namespace:
        return f"{model_name}@{namespace}@pp_rank:{pp_rank}@{block_hash_or_tail}@{head_or_tp_rank}"
    if pp_rank:
        raise ValueError("Mooncake PP keys require a layout namespace")
    return f"{model_name}@{block_hash_or_tail}@{head_or_tp_rank}"


def layerwise_topology_namespace(vllm_config: Any, kv_cache_config: Any = None) -> str:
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
    pcp_size = getattr(parallel, "prefill_context_parallel_size", 1)
    for stage in range(parallel.pipeline_parallel_size):
        if pcp_size > 1:
            # vLLM 0.33.0 derives the PP stage from rank // TP, ignoring PCP.
            # Fixed upstream: https://github.com/vllm-project/vllm/pull/65539
            # TODO: Remove with BaseKVPoolWorker's PP/PCP workaround once vLLM
            # 0.33.0 support is dropped.
            start, end = get_pp_indices(model.get_total_num_hidden_layers(), stage, parallel.pipeline_parallel_size)
        else:
            stage_config = copy(parallel)
            stage_config.rank = stage * parallel.tensor_parallel_size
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
    if kv_cache_config is not None and kv_cache_config.kv_cache_groups:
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


def pinned_group_stages(kv_cache_config: Any, parallel_config: Any, vllm_config: Any = None) -> dict[int, int]:
    """Return groups that have exactly one owning PP stage.

    PLE short-conv state is a single TP-replicated Mamba layer; a draft-only
    group is owned by the last stage. Pinning the stage keeps writer and
    lookup keys aligned when other stages project the group to empty.
    """
    pp_size = parallel_config.pipeline_parallel_size
    if pp_size <= 1 or kv_cache_config is None:
        return {}
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    ple_layer_ids = getattr(hf_config, "ple_layer_ids", None)
    single_ple = ple_layer_ids is None or len(ple_layer_ids) == 1
    pinned: dict[int, int] = {}
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        spec = group.kv_cache_spec
        specs = tuple(spec.kv_cache_specs.values()) if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        if specs and all(getattr(sub_spec, "is_draft", False) for sub_spec in specs):
            pinned[group_id] = pp_size - 1
        elif len(specs) == 1 and isinstance(specs[0], MambaSpec):
            sub_spec = specs[0]
            if single_ple and len(sub_spec.shapes) == 1 and getattr(sub_spec, "tp_replicated", False):
                pinned[group_id] = 0
        elif group.layer_names and all(".mtp." in name for name in group.layer_names):
            # Legacy fallback for configs that do not tag the spec as draft.
            # Empty groups are classified by is_draft above; do not pin an
            # arbitrary empty group here because it may be a target group.
            pinned[group_id] = pp_size - 1
    return pinned


def validate_pp_groups(
    kv_cache_config: Any,
    parallel_config: Any,
    pinned_group_ids: set[int] | dict[int, int] | None = None,
) -> None:
    """Fail closed unless every empty projected group has one pinned owner.

    Other empty groups would make an all-stage lookup report permanent misses
    or silently skip a group's state, so they still require a partition that
    covers every stage.
    """
    if parallel_config.pipeline_parallel_size == 1 or kv_cache_config is None:
        return
    pinned = set(pinned_group_ids or ())
    empty = [
        index
        for index, group in enumerate(kv_cache_config.kv_cache_groups)
        if not group.layer_names and index not in pinned
    ]
    if empty:
        raise ValueError(
            f"Mooncake layerwise PP requires each stage to own layers in every KV cache group; empty groups: {empty}. "
            "Use a partition covering all groups, pin a single-owner group, or disable layerwise pooling."
        )


def validate_dcp_groups(kv_cache_config: Any) -> None:
    """Reject cache groups that cannot be sharded across DCP ranks."""
    if kv_cache_config is None:
        return None
    groups = getattr(kv_cache_config, "kv_cache_groups", None) or []
    if not groups:
        return None
    group_block_sizes: list[int] = []
    for group in groups:
        spec = get_group_layout(group)
        specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
        for sub_spec in specs:
            if isinstance(sub_spec, SlidingWindowSpec):
                raise ValueError("Mooncake layerwise DCP does not support sliding-window cache groups.")
            if isinstance(sub_spec, MambaSpec) and getattr(sub_spec, "mamba_cache_mode", None) == "align":
                raise ValueError("Mooncake layerwise DCP does not support recurrent/align-state cache groups.")
            if not getattr(sub_spec, "dcp_sharded", False):
                raise ValueError(
                    "Mooncake layerwise DCP requires every cache group to be DCP-sharded; "
                    f"found {type(sub_spec).__name__}."
                )
        if not is_prefix_cacheable(spec):
            continue
        block_size_signature = group_block_size_signature(group)
        if len(block_size_signature) != 1:
            raise ValueError(
                "Mooncake layerwise DCP requires one block size per cache group; "
                f"got {block_size_signature} for layers {list(group.layer_names)}."
            )
        group_block_sizes.append(block_size_signature[0])
    if not group_block_sizes:
        return None
    smallest_block_size = min(group_block_sizes)
    if any(size % smallest_block_size for size in group_block_sizes):
        raise ValueError(
            "Mooncake layerwise DCP requires every cacheable block size to be a multiple "
            f"of the smallest block size ({smallest_block_size}); got {sorted(set(group_block_sizes))}."
        )


def group_block_size_signature(group) -> tuple[int, ...]:
    """Per-group page sizes, independent of how the spec is packaged.

    The scheduler and a worker can hold the *same* group in two different
    shapes: one merged spec versus a ``UniformTypeKVCacheSpecs`` mapping every
    layer name to its own spec. Both describe the same pages, so reduce either
    shape to the set of block sizes it contains rather than reading a single
    representative (which depends on dict order).
    """
    spec = get_group_layout(group)
    specs = spec.kv_cache_specs.values() if isinstance(spec, UniformTypeKVCacheSpecs) else (spec,)
    return tuple(sorted({int(sub.block_size) for sub in specs}))


def hybrid_layout_id(kv_cache_config, tp_size: int = 1, *, namespace: str = "") -> str:
    """Namespace every pool key, and must agree across processes.

    Only representation-independent fields participate. Hashing the spec
    objects does *not* work: the scheduler holds one merged spec per group
    while a worker holds the per-layer ``UniformTypeKVCacheSpecs`` for the same
    group, so ``asdict`` yields different JSON on each side. That produced two
    disjoint key spaces — writes landed under one prefix and the hit check
    queried another, so the pool never reported a hit, silently and with no
    error anywhere.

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
