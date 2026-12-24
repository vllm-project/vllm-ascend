# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from dataclasses import dataclass, field, replace

from vllm.config import VllmConfig
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    MLAAttentionSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSFAIndexerCacheSpec,
)


class Glm54CacheLayoutPolicy:
    """Pack independent window groups over the full group's MLA prefix."""

    @staticmethod
    def group_layers(vllm_config: VllmConfig, configs: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
        return get_glm54_kv_cache_groups(vllm_config, configs)

    @staticmethod
    def materialize(vllm_config: VllmConfig, groups: list[KVCacheGroup], num_blocks: int) -> KVCacheConfig:
        return get_glm54_kv_cache_config(vllm_config, groups, num_blocks)


@dataclass(frozen=True, slots=True, kw_only=True)
class Glm54WindowLayerConfig(KVCacheLayerConfig):
    """Keep the prefix read dependency separate from the shared MLA layout."""

    ascend_layout_policy = Glm54CacheLayoutPolicy
    source_layer_name: str


@dataclass
class Glm54CacheGroup(KVCacheGroup):
    """The full group records which prefix each window reads, independent of placement."""

    ascend_layout_policy = Glm54CacheLayoutPolicy
    source_layers: dict[str, str] = field(default_factory=dict, compare=False)


def is_glm54_model(config):
    model = getattr(config, "model_config", None)
    text = getattr(model, "hf_text_config", getattr(model, "hf_config", None))
    return getattr(text, "model_type", None) == "glm_loop_text"


def glm54_pd_child_index(children) -> int | None:
    """Return the unique PD reader's index in MultiConnector construction order."""
    matches = [
        i
        for i, child in enumerate(children)
        if child.get("kv_connector") in ("MooncakeConnectorV2", "MooncakePullConnector")
    ]
    return matches[0] if len(matches) == 1 else None


def is_glm54_cache_groups(groups):
    """Identify the native GLM-5.4 layout, whose windows can alias MLA slots."""
    if any(group.role is KVCacheGroupRole.HISPARSE_INDEXER for group in groups):
        return False
    return any(
        isinstance(spec, Glm54WindowCacheSpec) for group in groups for spec in get_group_layer_layouts(group).values()
    )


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
        if specs[name] != specs[owner] or not specs[owner].contiguous_cache_components:
            raise ValueError("GLM-5.4 shared cache layers require matching component layouts")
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

    # The Top-K producer is independent of the MLA page layout. Ignore its
    # role only for this comparison, preserving the specs for Core and the worker.
    def slot_specs(group: KVCacheGroup):
        return [
            replace(spec, is_index_group_leader=False)
            if isinstance(spec, MLAAttentionSpec) and spec.is_index_group_leader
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
