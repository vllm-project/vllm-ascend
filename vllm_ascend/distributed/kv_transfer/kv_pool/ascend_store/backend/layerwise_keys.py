# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Layout identity and wire keys shared by layerwise writers and lookups."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field
from typing import Any

from vllm.config.utils import hash_config
from vllm.distributed.utils import get_pp_indices
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import infer_group_block_sizes


def layerwise_cp_layout_digest(vllm_config: Any, kv_cache_config: KVCacheConfig, block_sizes: list[int]) -> str:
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
    revision = getattr(model, "revision", None)
    model_hash = getattr(model, "_ascend_cp_pool_model_hash", None)
    spec_hash = getattr(speculative, "_ascend_cp_pool_spec_hash", None)
    if speculative is not None and not isinstance(spec_hash, str):
        spec_hash = hash_config(speculative)
    identity = (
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
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


_BLOCK_HASH_PLACEHOLDER = "__vllm_ascend_block_hash__"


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
    _hit_check_key_templates: dict[tuple[int, int], tuple[str, ...] | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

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
        cache_key = (group_id, num_ranks)
        if cache_key not in self._hit_check_key_templates:
            templates = tuple(
                self.make_full_key(group_id, _BLOCK_HASH_PLACEHOLDER, rank, stage, pcp_rank, dcp_rank)
                for stage in stages
                for pcp_rank in range(pcp_size)
                for dcp_rank in range(dcp_size)
                for rank in range(num_ranks)
            )
            self._hit_check_key_templates[cache_key] = (
                templates if all(template.count(_BLOCK_HASH_PLACEHOLDER) == 1 for template in templates) else None
            )
        cached_templates = self._hit_check_key_templates[cache_key]
        if cached_templates is None:
            return [
                self.make_full_key(group_id, block_hash, rank, stage, pcp_rank, dcp_rank)
                for stage in stages
                for pcp_rank in range(pcp_size)
                for dcp_rank in range(dcp_size)
                for rank in range(num_ranks)
            ]
        return [template.replace(_BLOCK_HASH_PLACEHOLDER, block_hash) for template in cached_templates]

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
