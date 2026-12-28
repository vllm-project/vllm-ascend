# SPDX-License-Identifier: Apache-2.0
"""Resolve AscendStore topology and cache-group configuration."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.v1.core.kv_cache_utils import partial_hash_hits_enabled, resolve_dcp_kv_block_size
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_backing_bytes,
)


def is_kv_save_role(kv_role: str, save_decode_cache: bool) -> bool:
    return kv_role in ("kv_producer", "kv_both") or save_decode_cache


def is_capacity_only(vllm_config: VllmConfig) -> bool:
    """Whether this Decode node contributes storage without reading or writing pooled KV."""
    transfer = vllm_config.kv_transfer_config
    assert transfer is not None
    extra = transfer.kv_connector_extra_config
    return (
        transfer.kv_role == "kv_consumer"
        and transfer.kv_connector == "AscendStoreConnector"
        and not extra.get("enable_lookup", False)
        and not extra.get("save_decode_cache", False)
        and "store_tp_size" not in extra
        and not vllm_config.cache_config.enable_prefix_caching
    )


class PoolCachePolicy:
    """Shared transfer settings and block layout for the pool scheduler and worker."""

    capacity_only = False
    vllm_config: VllmConfig
    use_layerwise = False
    enable_partial_hash_hits = False
    layerwise_pmu = False
    pmu_namespace = ""

    def _init_transfer_policy(self, vllm_config: VllmConfig, use_layerwise: bool) -> None:
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None and transfer.kv_role is not None
        extra = transfer.kv_connector_extra_config
        self.kv_role = transfer.kv_role
        self.enable_lookup = extra.get("enable_lookup", self.kv_role != "kv_consumer")
        self.save_decode_cache = extra.get("save_decode_cache", False)
        self.can_put = is_kv_save_role(self.kv_role, self.save_decode_cache)
        self.capacity_only = is_capacity_only(vllm_config)
        self.load_async = extra.get("load_async", False)
        self.use_layerwise = use_layerwise
        self.use_eagle = False
        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens

    def _init_cache_blocks(
        self,
        kv_cache_config: KVCacheConfig,
        block_size: int,
        dcp_size: int,
        *,
        hisparse: bool,
        prefix_groups: list[int] | None = None,
    ) -> None:
        groups = kv_cache_config.kv_cache_groups
        self.original_block_size = infer_group_block_sizes(block_size, groups)
        self.grouped_block_size = infer_group_block_sizes(block_size, groups, dcp_size=dcp_size)
        self.cacheable_group_ids = infer_cacheable_group_ids(groups)
        if prefix_groups is not None:
            self.cacheable_group_ids = prefix_groups
        self.hash_block_size = kv_cache_config.hash_block_size
        self.lcm_block_size = math.lcm(*(self.grouped_block_size[i] for i in self.cacheable_group_ids))
        self.cache_transfer_granularity = infer_cache_transfer_granularity(
            self.grouped_block_size, self.lcm_block_size, self.cacheable_group_ids
        )

        # Capacity-only workers register storage but never address a prefix by hash.
        self.enable_partial_hash_hits = False
        if self.capacity_only:
            return
        for group_id in self.cacheable_group_ids:
            group_block_size = self.grouped_block_size[group_id]
            assert group_block_size % self.hash_block_size == 0, "block_size must be divisible by hash_block_size"
        fine_grained = (
            prefix_groups is None and not hisparse and kv_cache_config.cache_hit_alignment_tokens < self.lcm_block_size
        )
        self.layerwise_pmu = self.use_layerwise and fine_grained and self._supports_layerwise_pmu(kv_cache_config)
        self.enable_partial_hash_hits = fine_grained and (not self.use_layerwise or self.layerwise_pmu)

    def _supports_layerwise_pmu(self, config: KVCacheConfig) -> bool:
        # Both roles resolve this before constructing the coordinator. Offload
        # and worker topology fields are not initialized yet.
        engine = self.vllm_config
        cache = engine.cache_config
        if getattr(cache, "prefix_match_unit", None) != self.hash_block_size:
            return False
        parallel = engine.parallel_config
        extra = engine.kv_transfer_config.kv_connector_extra_config
        spec = engine.speculative_config
        groups = [config.kv_cache_groups[g] for g in self.cacheable_group_ids]
        managers = [g.manager_cls for g in groups]
        supported = (
            cache.enable_prefix_caching
            and config.cache_hit_alignment_tokens == self.hash_block_size
            and set(managers) == {FullAttentionManager, MambaManager}
            and partial_hash_hits_enabled(groups, self.hash_block_size, manager_classes=managers)
            and getattr(cache, "cache_dtype", "auto") in ("auto", "bfloat16", "bf16")
            and (spec is None or spec.method == "mtp")
            and parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and extra.get("backend", "mooncake").lower() in ("memcache", "mooncake")
            and "store_tp_size" not in extra
            and not (engine.additional_config or {}).get("enable_kvpp", False)
            and get_layerwise_reuse_backing_bytes(config) is None
        )
        if supported:
            steps = spec.num_speculative_tokens if spec is not None else 0
            self.pmu_namespace = f"{self.hash_block_size}:{self.num_hash_lookahead_tokens}:mtp{steps}"
            logger.info(
                "Layerwise PMU enabled: unit=%d, pages=%s, lookahead=%d, MTP steps=%d",
                self.hash_block_size,
                self.grouped_block_size,
                self.num_hash_lookahead_tokens,
                steps,
            )
        else:
            logger.warning_once(
                "Layerwise PMU requires resident Full Attention + Mamba caches, PP=PCP=DCP=1 "
                "and optional MTP. Using block-aligned pool hits."
            )
        return supported


@dataclass(frozen=True)
class TPMismatchInfo:
    enabled: bool
    peer_tp_size: int
    effective_tp_size: int
    local_heads_per_rank: int
    effective_heads_per_rank: int
    num_sub_keys: int


def _as_positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def infer_dcp_mismatch_info(
    kv_role: str,
    extra_config: Mapping[str, Any] | object,
    local_dcp_size: int | object,
    local_pcp_size: int | object = 1,
) -> bool:
    """Whether the peer P/D stage disagrees with this stage on CP layout.

    Both the layerwise GVA shard stride and the per-shard save-leader rule
    derive from the local dcp size/rank. In PD-disaggregation the producer
    and consumer are separate worker groups, so when they are started with
    unequal decode-context-parallel sizes they compute different shard
    layouts for the SAME pool region and silently corrupt the KV pool.

    The peer topology is carried through the flat peer keys used by the
    store connector path (``prefill_dcp_size`` / ``decode_dcp_size``),
    mirroring the existing ``prefill_tp_size`` / ``decode_tp_size``
    convention. When the key is absent the single-group path is assumed and
    the local layout is authoritative.
    """
    local_dcp_size = _as_positive_int(local_dcp_size, 1)
    local_pcp_size = _as_positive_int(local_pcp_size, 1)
    if not isinstance(extra_config, Mapping):
        return False
    if kv_role == "kv_consumer":
        peer_dcp_key = "prefill_dcp_size"
        peer_pcp_key = "prefill_pcp_size"
    elif kv_role == "kv_producer":
        peer_dcp_key = "decode_dcp_size"
        peer_pcp_key = "decode_pcp_size"
    else:
        return False
    peer_dcp_size = _as_positive_int(extra_config.get(peer_dcp_key, local_dcp_size), local_dcp_size)
    peer_pcp_size = _as_positive_int(extra_config.get(peer_pcp_key, local_pcp_size), local_pcp_size)
    return peer_dcp_size != local_dcp_size or peer_pcp_size != local_pcp_size


def infer_tp_mismatch_info(
    kv_role: str,
    extra_config: Mapping[str, Any] | object,
    local_tp_size: int | object,
    num_kv_heads: int | object,
    use_mla: bool,
    use_hybrid: bool = False,
) -> TPMismatchInfo:
    local_tp_size = _as_positive_int(local_tp_size, 1)
    num_kv_heads = _as_positive_int(num_kv_heads, 1)
    peer_tp_size = local_tp_size
    if isinstance(extra_config, Mapping):
        peer_key = "prefill_tp_size" if kv_role == "kv_consumer" else "decode_tp_size"
        peer_tp_size = _as_positive_int(extra_config.get(peer_key, local_tp_size), local_tp_size)

    effective_tp_size = max(local_tp_size, peer_tp_size)
    enabled = (
        peer_tp_size != local_tp_size
        and not use_mla
        and not use_hybrid
        and num_kv_heads >= effective_tp_size
        and num_kv_heads % effective_tp_size == 0
    )
    local_heads_per_rank = num_kv_heads // local_tp_size if local_tp_size <= num_kv_heads else 1
    effective_heads_per_rank = num_kv_heads // effective_tp_size if enabled else local_heads_per_rank
    num_sub_keys = local_heads_per_rank // effective_heads_per_rank if enabled else 1
    return TPMismatchInfo(
        enabled=enabled,
        peer_tp_size=peer_tp_size,
        effective_tp_size=effective_tp_size,
        local_heads_per_rank=local_heads_per_rank,
        effective_heads_per_rank=effective_heads_per_rank,
        num_sub_keys=num_sub_keys,
    )


def infer_cache_family_from_ratio(compress_ratio: int | None) -> str:
    if compress_ratio is None:
        return "default"
    if compress_ratio <= 1:
        return "c1"
    return f"c{compress_ratio}"


def _get_layer_compress_ratio(
    layer_name: str,
    compress_ratios: Sequence[int] | None,
    hf_config: Any | None = None,
) -> int | None:
    if compress_ratios is None:
        return None
    if getattr(hf_config, "model_type", None) == "deepseek_v4":
        from vllm_ascend.utils import extract_dsv4_layer_index, get_dsv4_compress_ratio

        return get_dsv4_compress_ratio(hf_config, extract_dsv4_layer_index(hf_config, layer_name))
    from vllm.model_executor.models.utils import extract_layer_index

    return compress_ratios[extract_layer_index(layer_name)]


def _get_group_spec_ratios(group: KVCacheGroup) -> set[int | None]:
    # Projected PP groups still need the whole group's physical layouts.
    specs = group.kv_cache_specs.values()
    return {getattr(spec, "compress_ratio", None) for spec in specs}


def infer_group_cache_families(
    kv_cache_groups: Sequence[KVCacheGroup],
    compress_ratios: Sequence[int] | None,
    hf_config: Any | None = None,
) -> list[str]:
    families: list[str] = []
    for group in kv_cache_groups:
        spec_ratios = _get_group_spec_ratios(group)
        if len(spec_ratios) == 1:
            families.append(infer_cache_family_from_ratio(next(iter(spec_ratios))))
            continue
        if len(spec_ratios) > 1:
            families.append("mixed")
            continue

        layer_names = list(getattr(group, "layer_names", []))
        if compress_ratios is None or not layer_names:
            families.append("default")
            continue

        group_ratios = {_get_layer_compress_ratio(layer_name, compress_ratios, hf_config) for layer_name in layer_names}
        if len(group_ratios) == 1:
            families.append(infer_cache_family_from_ratio(next(iter(group_ratios))))
        else:
            logger.debug(
                "KV cache group has mixed layer compress ratios %s for layers %s; using mixed cache family.",
                sorted(group_ratios, key=lambda ratio: -1 if ratio is None else ratio),
                layer_names,
            )
            families.append("mixed")
    return families


def uses_hybrid_kv_cache(scheduler_config: Any, kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
    return bool(
        not getattr(scheduler_config, "disable_hybrid_kv_cache_manager", False)
        and len(kv_cache_groups) > 1
        and (
            any(not issubclass(group.manager_cls, FullAttentionManager) for group in kv_cache_groups)
            or len({(group.block_size, group.dcp_sharded) for group in kv_cache_groups}) > 1
        )
    )


def infer_group_block_sizes(
    cache_block_size: int,
    kv_cache_groups: Sequence[KVCacheGroup],
    *,
    dcp_size: int = 1,
) -> list[int]:
    """Resolve token spans using the same sharding rule as Core's managers."""
    if not kv_cache_groups:
        return [cache_block_size * dcp_size]

    return [resolve_dcp_kv_block_size(group, dcp_size) for group in kv_cache_groups]


def get_sharded_mamba_group_ids(kv_cache_config: KVCacheConfig) -> set[int]:
    """Return IDs of Mamba cache groups whose states are not TP-replicated."""
    return {
        group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if any(isinstance(spec, MambaSpec) and not spec.tp_replicated for spec in group.kv_cache_specs.values())
    }


def infer_cacheable_group_ids(kv_cache_groups: Sequence[KVCacheGroup]) -> list[int]:
    group_ids = [i for i, group in enumerate(kv_cache_groups) if group.prefix_cacheable]
    assert group_ids, "AscendStore requires at least one prefix-cacheable KV cache group"
    return group_ids


def get_group_block_size(group_block_sizes: Sequence[int], group_id: int) -> int:
    return group_block_sizes[group_id] if group_id < len(group_block_sizes) else group_block_sizes[0]


def get_group_cache_family(group_cache_families: Sequence[str], group_id: int) -> str:
    return group_cache_families[group_id] if group_id < len(group_cache_families) else "default"


def infer_cache_transfer_granularity(
    group_block_sizes: Sequence[int],
    lcm_block_size: int,
    kv_cache_group_ids: Sequence[int],
) -> int:
    granularities = [lcm_block_size]
    for group_id in kv_cache_group_ids:
        granularities.append(get_group_block_size(group_block_sizes, group_id))
    return math.lcm(*granularities)
