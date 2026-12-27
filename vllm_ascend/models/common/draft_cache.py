# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DSpark ownership, shared backing and replicated draft pool placement."""

from dataclasses import dataclass, field, fields, replace

from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheLayerConfig, KVCacheTensor, MLAAttentionSpec

from vllm_ascend.attention.kv_cache_interface import get_shared_backing_layers
from vllm_ascend.core.kv_cache_protocols import SharedBackingGroups


@dataclass
class _DSparkKVCacheGroup(KVCacheGroup):
    # Keep global ownership when Core projects the group onto a PP rank.
    draft_prefix_only: bool = field(default=False, compare=False)
    resident_context: bool = field(default=False, compare=False)
    backing_layers: dict[str, str] = field(default_factory=dict, compare=False)


def get_shared_backing_groups(
    config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup] | None:
    """Ask the cache adapter for the layout before hybrid grouping unifies the windows."""
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != "dspark":
        return None
    for spec_type in dict.fromkeys(type(layer.spec) for layer in layer_configs.values()):
        plan: SharedBackingGroups | None = getattr(spec_type, "get_shared_backing_groups", None)
        if plan is None or (result := plan(config, layer_configs)) is None:
            continue
        groups, backing = result
        annotated = _annotate_dspark_groups(groups, layer_configs)
        annotated[1].backing_layers = backing
        return annotated
    return None


def _annotate_dspark_groups(groups, layer_configs):
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import resident_mla_context_group_ids

    resident_groups = set(resident_mla_context_group_ids(groups))
    return [
        _DSparkKVCacheGroup(
            **{f.name: getattr(group, f.name) for f in fields(KVCacheGroup)},
            draft_prefix_only=all(layer_configs[name].is_draft for name in group.layer_names),
            resident_context=i in resident_groups,
        )
        for i, group in enumerate(groups)
    ]


def _get_native_replicated_draft_pools(groups):
    """Reserve a disjoint backing region for each replicated dense draft group."""
    if not any(issubclass(group.manager_cls, MambaManager) for group in groups):
        return None
    target_groups = []
    draft_pools = []
    for group in groups:
        if (
            not group.dcp_sharded
            and (not isinstance(group, _DSparkKVCacheGroup) or group.draft_prefix_only)
            and issubclass(group.manager_cls, FullAttentionManager)
            and all(not isinstance(spec, MLAAttentionSpec) for spec in group.kv_cache_specs.values())
            and group.layer_names
        ):
            draft_pools.append([group])
        else:
            target_groups.append(group)
    if draft_pools and any(group.layer_names for group in target_groups):
        return [target_groups, *draft_pools]
    return None


def annotate_draft_groups(vllm_config, groups, layer_configs):
    speculative = getattr(vllm_config, "speculative_config", None)
    if speculative is not None and speculative.method == "dspark":
        return _annotate_dspark_groups(groups, layer_configs)
    return groups


def attach_draft_metadata(vllm_config, kv_cache_config):
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config is not None and speculative_config.method == "dspark":
        groups = kv_cache_config.kv_cache_groups
        kv_cache_config.dspark_context_group_ids = tuple(i for i, group in enumerate(groups) if group.resident_context)
        kv_cache_config.dspark_draft_only_group_ids = tuple(
            i for i, group in enumerate(groups) if group.draft_prefix_only
        )
        kv_cache_config.scheduler_metadata_fields += ("dspark_context_group_ids", "dspark_draft_only_group_ids")


def place_shared_backing(vllm_config, groups, num_blocks, build_pool):
    if not get_shared_backing_layers(groups):
        return None
    # Only materialize the target. The draft aliases its first BF16 descriptor.
    target, draft = groups
    config = build_pool(vllm_config, [target], num_blocks)
    config.kv_cache_groups = groups
    config.kv_cache_tensors.append(replace(config.kv_cache_tensors[0], layers=draft.layer_names))
    return config


def place_replicated_draft_pools(vllm_config, groups, num_blocks, build_pool):
    pools = _get_native_replicated_draft_pools(groups)
    if pools is None:
        return None
    configs = [build_pool(vllm_config, pool, num_blocks) for pool in pools]
    assert all(config.num_blocks == num_blocks for config in configs)
    pool_sizes = [max(tensor.size for tensor in config.kv_cache_tensors) for config in configs]
    size = sum(pool_sizes)
    tensors: list[KVCacheTensor] = []
    offset = 0
    for config, pool_size in zip(configs, pool_sizes):
        tensors.extend(replace(tensor, size=size, offset=offset + tensor.offset) for tensor in config.kv_cache_tensors)
        offset += pool_size
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=tensors,
        kv_cache_groups=groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
