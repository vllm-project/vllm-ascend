# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_config_builder import KVCacheConfigBuilder
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)

# vLLM 0.35 and 0.36 resolve layouts before the platform builder sees the layers.
_RESOLVE_BEFORE_GROUPING = not hasattr(KVCacheConfigBuilder, "filter_kv_cache_layouts")


def window_cache_spec(vllm_config: VllmConfig, source: MLAAttentionSpec) -> MLAAttentionSpec:
    """Each DCP rank stores a full window with its source's physical page layout."""
    if vllm_config.parallel_config.decode_context_parallel_size > 1:
        return replace(source, dcp_sharded=False)
    return source


@dataclass(frozen=True, slots=True, kw_only=True)
class Glm54WindowLayerConfig(KVCacheLayerConfig):
    """Keep the prefix read dependency separate from the shared MLA layout."""

    source_layer_name: str

    @staticmethod
    def layout_spec(vllm_config: VllmConfig, source: MLAAttentionSpec) -> MLAAttentionSpec:
        # Older Core would classify the replicated window as an independent
        # draft. Report the owner's layout until we form the window group.
        return source if _RESOLVE_BEFORE_GROUPING else window_cache_spec(vllm_config, source)


@dataclass
class Glm54CacheGroup(KVCacheGroup):
    """The full group records which prefix each window reads, independent of placement."""

    source_layers: dict[str, str] = field(default_factory=dict, compare=False)


def get_glm54_kv_cache_groups(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup]:
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        raise ValueError("GLM-5.4 requires the hybrid KV cache manager")
    specs = {name: replace(layer.spec, page_size_padded=None) for name, layer in layer_configs.items()}
    main, indexers, window = [], [], []
    for name in sorted(layer_configs, key=extract_layer_index):
        layer = layer_configs[name]
        if isinstance(layer.spec, AscendSFAIndexerCacheSpec):
            indexers.append(name)
        elif isinstance(layer.spec, AscendMLAAttentionSpec) and layer.manager_cls is FullAttentionManager:
            main.append(name)
        elif isinstance(layer.spec, AscendMLAAttentionSpec) and layer.manager_cls is SlidingWindowManager:
            window.append(name)
        else:
            raise ValueError(f"Unexpected GLM-5.4 cache role: {name}")
    if not main or not window:
        raise ValueError("Unexpected GLM-5.4 cache roles")
    if len({spec.block_size for spec in specs.values()}) != 1:
        raise ValueError("GLM-5.4 cache owners must share one logical block size")
    owners = {extract_layer_index(name) for name in main}
    for name in indexers:
        if extract_layer_index(name) not in owners:
            raise ValueError(f"Indexer has no physical attention owner: {name}")
    windows: dict[int, list[str]] = defaultdict(list)
    sources = {}
    for name in window:
        layer = layer_configs[name]
        if not isinstance(layer, Glm54WindowLayerConfig) or layer.source_layer_name not in main:
            raise ValueError(f"Loop cache has no physical attention owner: {name}")
        owner = layer.source_layer_name
        source = specs[owner]
        assert isinstance(source, AscendMLAAttentionSpec)
        if specs[name] != layer.layout_spec(vllm_config, source) or not source.contiguous_cache_components:
            raise ValueError("GLM-5.4 shared cache layers require matching component layouts")
        specs[name] = window_cache_spec(vllm_config, source)
        params = layer.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        windows[params.sliding_window].append(name)
        sources[name] = owner

    def members(names):
        return {name: replace(layer_configs[name], spec=specs[name]) for name in names}

    groups = [Glm54CacheGroup.from_layers(members(main + indexers), source_layers=sources)]
    for size in sorted(windows):
        # Within a group every layer uses the same block IDs. Start a new
        # block table before the next window would overlap an indexer.
        names = windows[size]
        for start in range(0, len(names), len(main)):
            groups.append(KVCacheGroup.from_layers(members(names[start : start + len(main)])))
    return groups


def get_glm54_kv_cache_config(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup], num_blocks: int
) -> KVCacheConfig:
    # Only the layer-compact worker allocator shares the main and window backing.
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    if layout not in (KVCacheLayout.LBNHC, KVCacheLayout.LBHNC):
        raise ValueError(f"GLM-5.4 requires LBNHC or LBHNC KV cache layout, got {layout.name}")

    # Top-K ownership and DCP sharding do not affect physical page layout.
    # Normalize only for comparison, preserving the specs for Core and the worker.
    def slot_specs(group: KVCacheGroup):
        return [
            replace(window_cache_spec(vllm_config, spec), is_index_group_leader=False)
            if isinstance(spec, MLAAttentionSpec)
            else spec
            for spec in group.kv_cache_specs.values()
        ]

    full = slot_specs(kv_cache_groups[0])
    for group in kv_cache_groups[1:]:
        if slot_specs(group) != full[: len(group.kv_cache_specs)]:
            raise ValueError("GLM-5.4 overlaid cache slots require matching component layouts")

    place = kv_cache_planning.get_kv_cache_config_from_groups
    if hasattr(kv_cache_planning, "_overlaid_layers_match"):
        return place(vllm_config, kv_cache_groups, num_blocks)

    # TODO: Remove this fallback once main2main supports matching prefixes with
    # mixed page sizes (past cd32c411e0). Let Core place each group at zero,
    # then give the window descriptors the full group's backing size.
    plan = place(vllm_config, kv_cache_groups[:1], num_blocks)
    tensors = list(plan.kv_cache_tensors)
    for group in kv_cache_groups[1:]:
        windows = place(vllm_config, [group], num_blocks)
        tensors.extend(replace(t, size=tensors[0].size) for t in windows.kv_cache_tensors)
    return replace(plan, kv_cache_groups=kv_cache_groups, kv_cache_tensors=tensors)


class Glm54KVCacheConfigBuilder(AscendKVCacheConfigBuilder):
    """Pack independent window groups over the full group's MLA prefix."""

    def _select_layout_layers(
        self, vllm_config: VllmConfig, layer_configs: Sequence[KVCacheLayerConfig]
    ) -> Sequence[KVCacheLayerConfig]:
        if vllm_config.parallel_config.decode_context_parallel_size == 1:
            return layer_configs
        # The source constrains its replicated window's layout. Independent
        # drafts still participate in the upstream mixed-page checks.
        return [layer for layer in layer_configs if not isinstance(layer, Glm54WindowLayerConfig)]

    def _get_model_kv_cache_groups(self, vllm_config, layer_configs):
        if not any(isinstance(layer, Glm54WindowLayerConfig) for layer in layer_configs.values()):
            return None
        return get_glm54_kv_cache_groups(vllm_config, layer_configs)

    def _build_model_kv_cache_config(self, vllm_config, kv_cache_groups, num_blocks):
        if not kv_cache_groups or not isinstance(kv_cache_groups[0], Glm54CacheGroup):
            return None
        return get_glm54_kv_cache_config(vllm_config, kv_cache_groups, num_blocks)
