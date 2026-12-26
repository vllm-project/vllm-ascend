# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import dataclass, field, replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
)

from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
    AscendSlidingWindowMLASpec,
)


class Glm54CacheLayoutPolicy:
    """Use the same window ownership decisions for planning and allocation."""

    @staticmethod
    def group_layers(vllm_config: VllmConfig, configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
        return get_glm54_kv_cache_groups(vllm_config, configs)

    @staticmethod
    def pool_bytes_per_block(vllm_config: VllmConfig, groups: list[KVCacheGroup]) -> int | None:
        # Ask Core to materialize one block. Later windows without an alias
        # then contribute exactly the same pages as in the final allocation.
        return None

    @staticmethod
    def materialize(vllm_config: VllmConfig, groups: list[KVCacheGroup], num_blocks: int) -> KVCacheConfig:
        return get_glm54_kv_cache_config(vllm_config, groups, num_blocks)


@dataclass(frozen=True, kw_only=True)
class Glm54WindowCacheSpec(AscendSlidingWindowMLASpec):
    ascend_layout_policy = Glm54CacheLayoutPolicy
    inherits_owner_layout = True

    kv_lora_rank: int
    qk_rope_head_dim: int
    contiguous_cache_components: bool = True
    max_tp_shards: int | None = 1
    uses_packed_sfa_main_cache: bool = False
    # The entry read by a window is independent of its storage layout.
    source_layer_name: str | None = field(default=None, compare=False)
    source_layer_index: int | None = field(default=None, compare=False)

    def can_share_with(self, source: AscendMLAAttentionSpec) -> bool:
        return (
            self.page_size_bytes == source.page_size_bytes
            and self.dtype == source.dtype
            and self.num_kv_heads == source.num_kv_heads
            and self.head_size == source.head_size
            and self.kv_lora_rank == source.kv_lora_rank
            and self.qk_rope_head_dim == source.qk_rope_head_dim
            and self.uses_packed_sfa_main_cache == source.uses_packed_sfa_main_cache
            and source.contiguous_cache_components
        )


class Glm54CacheGroup(KVCacheGroup):
    ascend_layout_policy = Glm54CacheLayoutPolicy


@dataclass
class Glm54WindowCacheGroup(Glm54CacheGroup):
    source_layers: dict[str, str] = field(default_factory=dict, compare=False)
    backing_layers: dict[str, str] = field(default_factory=dict, compare=False)


def get_glm54_kv_cache_groups(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup]:
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM-5.4 requires the hybrid KV cache manager")
    specs = {name: replace(layer.spec, page_size_padded=None) for name, layer in layer_configs.items()}
    main = sorted(
        (name for name, spec in specs.items() if isinstance(spec, AscendMLAAttentionSpec)), key=extract_layer_index
    )
    indexers = sorted(
        (name for name, spec in specs.items() if isinstance(spec, AscendSFAIndexerCacheSpec)),
        key=extract_layer_index,
    )
    window = sorted(
        (name for name, spec in specs.items() if isinstance(spec, Glm54WindowCacheSpec)), key=extract_layer_index
    )
    if not main or not window or len(main) + len(indexers) + len(window) != len(specs):
        raise ValueError("Unexpected GLM-5.4 cache roles")
    if len({spec.block_size for spec in specs.values()}) != 1:
        raise ValueError("GLM-5.4 cache owners must share one logical block size")
    owners = {extract_layer_index(name): name for name in main}
    for name in indexers:
        if extract_layer_index(name) not in owners:
            raise ValueError(f"Indexer has no physical attention owner: {name}")
    windows: dict[int, dict[str, str]] = defaultdict(dict)
    for name in window:
        spec = specs[name]
        owner = spec.source_layer_name
        if owner is None:
            # Some callers construct specs directly with only a layer index.
            index = spec.source_layer_index if spec.source_layer_index is not None else extract_layer_index(name)
            owner = owners.get(index)
        if owner is None or not isinstance(specs.get(owner), AscendMLAAttentionSpec):
            raise ValueError(f"Loop cache has no physical attention owner: {name}")
        if not spec.can_share_with(specs[owner]):
            raise ValueError("GLM-5.4 shared cache layers require matching component layouts")
        windows[spec.sliding_window][name] = owner

    def members(names):
        return {name: replace(layer_configs[name], spec=specs[name]) for name in names}

    groups: list[KVCacheGroup] = [Glm54CacheGroup.from_layers(members(main + indexers))]
    for size in sorted(windows):
        sources = windows[size]
        group = Glm54WindowCacheGroup.from_layers(members(sources), source_layers=sources)
        # Layers in one group use the same block IDs. Only the first window
        # for each owner may reuse its storage within this group.
        claimed = set()
        for name, owner in sources.items():
            if owner not in claimed:
                group.backing_layers[name] = owner
                claimed.add(owner)
        groups.append(group)
    return groups


def get_glm54_kv_cache_config(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup], num_blocks: int
) -> KVCacheConfig:
    # Core projects specs onto each worker but preserves the global backing map.
    aliases = {
        name: owner
        for group in kv_cache_groups
        if isinstance(group, Glm54WindowCacheGroup)
        for name, owner in group.backing_layers.items()
        if name in group.kv_cache_specs
    }
    pages = {
        name: spec.page_size_bytes
        for group in kv_cache_groups
        for name, spec in group.kv_cache_specs.items()
        if name not in aliases
    }
    pool_size = num_blocks * sum(pages.values())
    tensors = {}
    offset = 0
    for name, page_bytes in pages.items():
        tensors[name] = KVCacheTensor(
            size=pool_size, layers=[name], offset=offset, block_stride=page_bytes, layer_stride=0
        )
        offset += num_blocks * page_bytes
    for name, owner in aliases.items():
        tensors[owner].layers.append(name)
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=list(tensors.values()),
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=vllm_config.cache_config.prefix_cache_retention_interval,
    )
