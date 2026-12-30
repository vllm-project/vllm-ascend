# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Layout identity and wire keys shared by layerwise writers and lookups."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, field
from typing import Any

from vllm.config import VllmConfig
from vllm.config.utils import hash_config
from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import infer_group_block_sizes

_SPEC_QUANT_FLAGS = (
    "cache_sparse_li_c8",
    "cache_sparse_li_c4",
    "cache_sparse_sfa_c8",
    "cache_sparse_sfa_turboquant",
    "cache_sparse_sfa_hif8",
)


def _is_dtype_value(value: Any) -> bool:
    return isinstance(value, str) or type(value).__name__ == "dtype"


def _normalize_dtype_name(dtype: Any) -> str:
    return str(dtype).removeprefix("torch.")


def _iter_group_specs(group: Any) -> list[Any]:
    specs_map = getattr(group, "kv_cache_specs", None)
    if isinstance(specs_map, Mapping):
        raw_specs = list(specs_map.values())
    else:
        single = getattr(group, "kv_cache_spec", None)
        raw_specs = [single] if single is not None else []
    specs: list[Any] = []
    for spec in raw_specs:
        nested = getattr(spec, "kv_cache_specs", None)
        if isinstance(nested, Mapping):
            specs.extend(nested.values())
        elif spec is not None:
            specs.append(spec)
    return specs


def _spec_dtype_signature(spec: Any) -> tuple[Any, ...] | None:
    dtypes = getattr(spec, "dtypes", None)
    dtype = getattr(spec, "dtype", None)
    if isinstance(dtypes, (tuple, list)) and dtypes and all(_is_dtype_value(d) for d in dtypes):
        primary: tuple[str, ...] = tuple(_normalize_dtype_name(d) for d in dtypes)
    elif _is_dtype_value(dtype):
        primary = (_normalize_dtype_name(dtype),)
    else:
        return None
    raw_scale_dim = getattr(spec, "scale_dim", 0)
    scale_dim = (
        raw_scale_dim
        if isinstance(raw_scale_dim, int) and not isinstance(raw_scale_dim, bool) and raw_scale_dim > 0
        else 0
    )
    raw_scale_dtype = getattr(spec, "scale_dtype", None) if scale_dim else None
    scale_dtype = _normalize_dtype_name(raw_scale_dtype) if _is_dtype_value(raw_scale_dtype) else ""
    flags = tuple(flag for flag in _SPEC_QUANT_FLAGS if getattr(spec, flag, False) is True)
    if not scale_dim and not flags:
        return (primary,)
    return (primary, scale_dim, scale_dtype, flags)


def group_dtype_signature(group: Any) -> tuple[tuple[Any, ...], ...]:
    """Canonical per-group dtype and quantization-scale signature."""
    return tuple(sorted({sig for spec in _iter_group_specs(group) if (sig := _spec_dtype_signature(spec)) is not None}))


def resolved_kv_cache_dtype_signatures(
    vllm_config: VllmConfig | None,
    kv_cache_config: KVCacheConfig | None,
    *,
    pp_size: int | None = None,
) -> tuple[Any, ...] | None:
    """Resolve per-group KV cache dtype signatures consistently across roles.

    Prefer global group specs so the scheduler and every projected PP stage
    derive the same signature even when a stage owns no layers in a group.
    Fall back to explicit ``attention_config.indexer_kv_dtype`` only when no
    resolved cache specs are available.
    """
    if kv_cache_config is not None:
        local_groups = tuple(getattr(kv_cache_config, "kv_cache_groups", None) or ())
        global_groups = tuple(getattr(kv_cache_config, "global_kv_cache_groups", None) or ())
        use_global = bool(global_groups) and (not local_groups or len(global_groups) == len(local_groups))
        source_groups = global_groups if use_global else local_groups
        owner_stages = None if use_global else getattr(kv_cache_config, "pp_group_owner_stages", None)
        expected_stages = 0
        if isinstance(owner_stages, Mapping) and owner_stages:
            expected_stages = (
                pp_size
                if pp_size is not None
                else max((stage for stages in owner_stages.values() for stage in stages), default=-1) + 1
            )
        per_group: list[tuple[tuple[Any, ...], ...]] = []
        for group_id, group in enumerate(source_groups):
            if (
                expected_stages > 1
                and isinstance(owner_stages, Mapping)
                and len(owner_stages.get(group_id, ())) < expected_stages
            ):
                per_group.append(())
            else:
                per_group.append(group_dtype_signature(group))
        if any(per_group):
            return tuple(per_group)
    attention_config = getattr(vllm_config, "attention_config", None) if vllm_config is not None else None
    indexer_kv_dtype = getattr(attention_config, "indexer_kv_dtype", None)
    if isinstance(indexer_kv_dtype, str) and indexer_kv_dtype and indexer_kv_dtype != "auto":
        return ("indexer_kv_dtype", indexer_kv_dtype)
    return None


def layerwise_cp_layout_digest(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, block_sizes: list[int]) -> str:
    """Fingerprint the layout shared by the scheduler and every projected PP stage."""
    parallel = vllm_config.parallel_config
    model = vllm_config.model_config
    cache = copy(vllm_config.cache_config)
    # Core can rewrite CacheConfig.block_size after workers are spawned.
    # Use the resolved group specs, never worker-local layer membership.
    cache.block_size = min(infer_group_block_sizes(cache.block_size, kv_cache_config.kv_cache_groups))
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
    revision = model.revision
    model_hash = getattr(model, "_ascend_cp_pool_model_hash", None)
    spec_hash = getattr(speculative, "_ascend_cp_pool_spec_hash", None)
    if speculative is not None and not isinstance(spec_hash, str):
        spec_hash = hash_config(speculative)
    identity: tuple[Any, ...] = (
        str(model.model),
        str(getattr(revision, "resolved", revision)),
        str(model.code_revision),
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
    dtype_signatures = resolved_kv_cache_dtype_signatures(
        vllm_config,
        kv_cache_config,
        pp_size=parallel.pipeline_parallel_size,
    )
    if dtype_signatures is not None:
        identity += (dtype_signatures,)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def with_mtp_layer_order_namespace(vllm_config: VllmConfig, namespace: str) -> str:
    """Keep stores written with the old GLM loop draft ordering out of hit checks."""
    speculative_config = vllm_config.speculative_config
    if speculative_config is None or speculative_config.method != "mtp":
        return namespace
    if getattr(vllm_config.model_config.hf_text_config, "loop_physical_num_hidden_layers", None) is None:
        return namespace
    version = "glm-loop-mtp-layer-order-v3"
    return f"{namespace}:{version}" if namespace else version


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

    def uses_dcp_keys(self, group_id: int) -> bool:
        return self.dcp_size > 1 and (self.dcp_sharded_group_ids is None or group_id in self.dcp_sharded_group_ids)

    def _add_shard_coordinates(self, key: str, group_id: int, pcp_rank: int, dcp_rank: int | None) -> str:
        if self.namespace:
            key = f"{key}@layout:{self.namespace}"
        if self.pcp_size > 1 and group_id in self.pcp_sharded_group_ids:
            # State head partitions depend on the PCP topology.
            key = f"{key}@pcp_size:{self.pcp_size}@pcp_rank:{pcp_rank}"
        if self.uses_dcp_keys(group_id):
            if dcp_rank is None:
                raise ValueError("dcp_rank is required when dcp_size > 1")
            key = f"{key}@dcp_size:{self.dcp_size}@dcp_rank:{dcp_rank}"
        return key

    def make_hit_check_keys(self, group_id: int, block_hash: str, num_ranks: int) -> list[str]:
        """Require every distinct shard on every PP stage."""
        pcp_size = self.pcp_size if group_id in self.pcp_sharded_group_ids else 1
        dcp_size = self.dcp_size if self.uses_dcp_keys(group_id) else 1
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
