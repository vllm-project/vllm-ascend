# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Layout identity and wire keys shared by layerwise writers and lookups."""

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from vllm.config.utils import hash_config
from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import infer_group_block_sizes


def _normalize_dtype(dtype: Any) -> str:
    """Serialize a torch.dtype or dtype string without importing torch."""
    if isinstance(dtype, str):
        return dtype
    dtype_type = type(dtype)
    if dtype_type.__module__ == "torch" and dtype_type.__name__ == "dtype":
        return str(dtype)
    return ""


def _iter_group_specs(group: Any) -> tuple[Any, ...]:
    """Extract per-layer KV cache specs across vLLM main and 0.35.0 groups."""
    kv_cache_specs = getattr(group, "kv_cache_specs", None)
    if isinstance(kv_cache_specs, Mapping) and kv_cache_specs:
        raw_specs: tuple[Any, ...] = tuple(kv_cache_specs.values())
    else:
        distinct_specs = getattr(group, "distinct_specs", None)
        if isinstance(distinct_specs, (tuple, list)) and distinct_specs:
            raw_specs = tuple(distinct_specs)
        else:
            spec = getattr(group, "kv_cache_spec", None)
            raw_specs = (spec,) if spec is not None else ()

    unwrapped: list[Any] = []
    for spec in raw_specs:
        nested = getattr(spec, "kv_cache_specs", None)
        if isinstance(nested, Mapping) and nested:
            unwrapped.extend(nested.values())
        else:
            unwrapped.append(spec)
    return tuple(unwrapped)


def _spec_format_signature(spec: Any) -> tuple[Any, ...] | None:
    """Representation-independent storage format signature for one KV cache spec."""
    raw_dtypes = getattr(spec, "dtypes", None)
    if isinstance(raw_dtypes, (tuple, list)) and raw_dtypes:
        dtypes = tuple(name for item in raw_dtypes if (name := _normalize_dtype(item)))
    else:
        single_dtype = _normalize_dtype(getattr(spec, "dtype", None))
        dtypes = (single_dtype,) if single_dtype else ()
    if not dtypes:
        return None

    raw_head_size = getattr(spec, "head_size", None)
    head_size = raw_head_size if isinstance(raw_head_size, int) and not isinstance(raw_head_size, bool) else 0

    raw_scale_dim = getattr(spec, "scale_dim", 0)
    scale_dim = (
        raw_scale_dim
        if isinstance(raw_scale_dim, int) and not isinstance(raw_scale_dim, bool) and raw_scale_dim > 0
        else 0
    )
    scale_dtype = _normalize_dtype(getattr(spec, "scale_dtype", None)) if scale_dim > 0 else ""

    raw_quant_mode = getattr(spec, "kv_quant_mode", None)
    quant_mode = ""
    if raw_quant_mode is not None:
        mode_name = getattr(raw_quant_mode, "name", None)
        mode_value = getattr(raw_quant_mode, "value", raw_quant_mode)
        if isinstance(mode_name, str) and mode_name and mode_name.upper() != "NONE" and mode_value != 0:
            quant_mode = mode_name
        elif isinstance(raw_quant_mode, str) and raw_quant_mode and raw_quant_mode.upper() != "NONE":
            quant_mode = raw_quant_mode

    quant_flags = tuple(
        flag
        for flag in (
            "cache_sparse_li_c4",
            "cache_sparse_li_c8",
            "cache_sparse_sfa_c8",
            "cache_sparse_sfa_turboquant",
            "cache_sparse_sfa_hif8",
        )
        if getattr(spec, flag, False) is True
    )

    raw_cache_dtype_str = getattr(spec, "cache_dtype_str", None)
    cache_dtype_str = (
        raw_cache_dtype_str if isinstance(raw_cache_dtype_str, str) and raw_cache_dtype_str not in ("", "auto") else ""
    )

    raw_tokens_per_state = getattr(spec, "tokens_per_state", None)
    tokens_per_state = ""
    if isinstance(raw_tokens_per_state, int) and not isinstance(raw_tokens_per_state, bool):
        if raw_tokens_per_state > 1:
            tokens_per_state = str(raw_tokens_per_state)
    elif isinstance(raw_tokens_per_state, Fraction) and raw_tokens_per_state > 0 and raw_tokens_per_state != 1:
        tokens_per_state = str(raw_tokens_per_state)

    return (
        dtypes,
        head_size,
        scale_dim,
        scale_dtype,
        quant_mode,
        quant_flags,
        cache_dtype_str,
        tokens_per_state,
    )


def group_spec_format_signature(group: Any) -> tuple[tuple[Any, ...], ...]:
    """Deduplicated, sorted storage-format signatures for all specs in a group."""
    signatures = {sig for spec in _iter_group_specs(group) if (sig := _spec_format_signature(spec)) is not None}
    return tuple(sorted(signatures))


def resolve_layout_groups(kv_cache_config: Any) -> tuple[Any, ...]:
    """Return globally ordered KV cache groups when available, else local groups."""
    if kv_cache_config is None:
        return ()
    raw_local = getattr(kv_cache_config, "kv_cache_groups", None)
    local_groups = tuple(raw_local) if isinstance(raw_local, (tuple, list)) else ()
    raw_global = getattr(kv_cache_config, "global_kv_cache_groups", None)
    global_groups = tuple(raw_global) if isinstance(raw_global, (tuple, list)) else ()
    if global_groups and (not local_groups or len(global_groups) == len(local_groups)):
        return global_groups
    return local_groups or global_groups


def kv_cache_spec_format_signature(kv_cache_config: Any, vllm_config: Any = None) -> tuple[Any, ...] | None:
    """Resolve the storage-format fingerprint for layerwise pool keys.

    Prefer resolved per-group KV cache specs over raw config strings so that
    ``indexer_kv_dtype="auto"`` shares keys with the explicit dtype it resolves
    to on the same hardware, while isolating deployments whose resolved cache
    formats differ (for example A5 FP8+FP32 scale vs A3 INT8+FP16 scale).
    Fall back to explicit ``attention_config.indexer_kv_dtype`` only when no
    resolved KV cache specs are available.
    """
    groups = resolve_layout_groups(kv_cache_config)
    if groups:
        group_signatures = tuple(group_spec_format_signature(group) for group in groups)
        if any(group_signatures):
            return ("specs", group_signatures)
    attention_config = getattr(vllm_config, "attention_config", None)
    indexer_kv_dtype = getattr(attention_config, "indexer_kv_dtype", None)
    if isinstance(indexer_kv_dtype, str) and indexer_kv_dtype not in ("", "auto"):
        return ("indexer_kv_dtype", indexer_kv_dtype)
    return None


def layerwise_cp_layout_digest(vllm_config: Any, kv_cache_config: Any, block_sizes: list[int]) -> str:
    """Fingerprint the layout shared by the scheduler and every projected PP stage."""
    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    cache = copy(vllm_config.cache_config)
    # Core can rewrite CacheConfig.block_size after workers are spawned.
    # Use the resolved group specs, never worker-local layer membership.
    cache.block_size = min(infer_group_block_sizes(cache.block_size, getattr(kv_cache_config, "kv_cache_groups", None)))
    # A projected PP group may have no local state layers. Use only the
    # global layout to preserve existing single-span keys on every stage.
    # Without a unique global span, the ordered block_sizes identify spans.
    global_groups = getattr(kv_cache_config, "global_kv_cache_groups", ()) or ()
    mamba_sizes = {
        spec.block_size
        for group in global_groups
        for spec in group.kv_cache_specs.values()
        if isinstance(spec, MambaSpec)
    }
    cache.mamba_block_size = next(iter(mamba_sizes)) if len(mamba_sizes) == 1 else None
    partitions = [
        get_pp_indices(model.get_total_num_hidden_layers(), stage, parallel.pipeline_parallel_size)
        for stage in range(parallel.pipeline_parallel_size)
    ]
    speculative = vllm_config.speculative_config
    load_config = getattr(vllm_config, "load_config", None)
    revision = getattr(model, "revision", None)
    model_hash = getattr(model, "_ascend_cp_pool_model_hash", None)
    spec_hash = getattr(speculative, "_ascend_cp_pool_spec_hash", None)
    if speculative is not None and not isinstance(spec_hash, str):
        spec_hash = hash_config(speculative)
    identity: tuple[Any, ...] = (
        str(model.model),
        str(getattr(revision, "resolved", revision)),
        str(getattr(model, "code_revision", None)),
        model_hash if isinstance(model_hash, str) else hash_config(model),
        hash_config(cache),
        spec_hash,
        hash_config(load_config) if load_config is not None else None,
        parallel.tensor_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
        parallel.cp_kv_cache_interleave_size,
        partitions,
        block_sizes,
    )
    spec_format = kv_cache_spec_format_signature(kv_cache_config, vllm_config=vllm_config)
    if spec_format is not None:
        identity += (spec_format,)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class LayerwiseKeyBuilder:
    # The backend binds model/layout identity; callers supply only coordinates.
    make_base_key: Callable[[int, str, int, int], str]
    pp_size: int
    pcp_size: int = 1
    pcp_sharded_group_ids: set[int] = field(default_factory=set)
    dcp_size: int = 1
    dcp_sharded_group_ids: set[int] | None = None
    namespace: str = ""
    # PP stage owners per group. Groups absent here fall back to every stage.
    owner_stages: dict[int, tuple[int, ...]] = field(default_factory=dict)

    def make_full_key(
        self,
        group_id: int,
        block_hash: str,
        rank: int,
        stage: int,
        pcp_rank: int = 0,
        dcp_rank: int | None = None,
    ) -> str:
        key = self.make_base_key(group_id, block_hash, rank, stage)
        return self._add_shard_coordinates(key, group_id, pcp_rank, dcp_rank)

    def _uses_dcp_keys(self, group_id: int) -> bool:
        return self.dcp_size > 1 and (self.dcp_sharded_group_ids is None or group_id in self.dcp_sharded_group_ids)

    def _add_shard_coordinates(self, key: str, group_id: int, pcp_rank: int, dcp_rank: int | None) -> str:
        if self.namespace:
            key = f"{key}@layout:{self.namespace}"
        if self.pcp_size > 1 and group_id in self.pcp_sharded_group_ids:
            # State head partitions depend on the PCP topology.
            key = f"{key}@pcp_size:{self.pcp_size}@pcp_rank:{pcp_rank}"
        if self._uses_dcp_keys(group_id):
            if dcp_rank is None:
                raise ValueError("dcp_rank is required when dcp_size > 1")
            key = f"{key}@dcp_size:{self.dcp_size}@dcp_rank:{dcp_rank}"
        return key

    def make_hit_check_keys(self, group_id: int, block_hash: str, num_ranks: int) -> list[str]:
        """Require every distinct shard on every PP stage."""
        pcp_size = self.pcp_size if group_id in self.pcp_sharded_group_ids else 1
        dcp_size = self.dcp_size if self._uses_dcp_keys(group_id) else 1
        stages = self.owner_stages.get(group_id, range(self.pp_size))
        return [
            self.make_full_key(group_id, block_hash, rank, stage, pcp_rank, dcp_rank)
            for stage in stages
            for pcp_rank in range(pcp_size)
            for dcp_rank in range(dcp_size)
            for rank in range(num_ranks)
        ]

    def make_partial_key(
        self,
        model_name: str,
        req_id: str,
        group_id: int,
        block_index: int,
        end_token: int,
        head_or_tp_rank: int,
        pp_rank: int = 0,
        pcp_rank: int = 0,
        dcp_rank: int | None = None,
    ) -> str:
        """Address of one in-flight partial save object (GVA plane).

        Partial saves are addressed by request coordinates rather than block
        hashes: the object is renamed to the full hash key only after the
        last range write commits, so an interrupted save never satisfies a
        hit check. The format is the Memcache wire protocol's and must not
        drift from the scheduler's full-key format.
        """
        pp_tag = f"@pp{pp_rank}" if self.pp_size > 1 else ""
        key = f"{model_name}@partial@{req_id}@{group_id}@{block_index}@{end_token}{pp_tag}@{head_or_tp_rank}"
        return self._add_shard_coordinates(key, group_id, pcp_rank, dcp_rank)
