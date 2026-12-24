# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Draft cache grouping optimization for DSpark."""

from collections import defaultdict
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.v1.core import kv_cache_planning
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole, KVCacheLayerConfig

from vllm_ascend.attention.kv_cache_interface import AscendSFAIndexerCacheSpec


def select_hisparse_groups_for_dspark(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    baseline: list[KVCacheGroup],
    builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
) -> list[KVCacheGroup]:
    """Regroup draft layers when doing so saves device bytes per request."""
    if not _supports_hisparse_dspark_regrouping(vllm_config):
        return baseline

    split = _split_baseline_groups(layer_configs, baseline)
    if split is None:
        return baseline
    non_draft_groups, draft_layers, enable_kv_transfer = split

    best_draft_groups = _pick_best_draft_groups(
        vllm_config, baseline, non_draft_groups, draft_layers, enable_kv_transfer, builder=builder
    )
    if best_draft_groups is None:
        return baseline
    return [*non_draft_groups, *best_draft_groups]


def _hisparse_device_cost(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
    builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
) -> tuple[int, int]:
    """Return Core's estimated device bytes per request and shared block stride."""
    if builder is None:
        builder = kv_cache_planning.DefaultKVCacheConfigBuilder()
    device_bytes = kv_cache_planning._max_memory_usage_bytes_from_groups(builder, vllm_config, groups)
    stride = kv_cache_planning._pool_bytes_per_block(vllm_config, groups)
    return device_bytes, stride


def _supports_hisparse_dspark_regrouping(vllm_config: VllmConfig) -> bool:
    """Check whether HiSparse and block-outermost hybrid KV cache layout are enabled."""
    transfer = getattr(vllm_config, "kv_transfer_config", None)
    has_hisparse = transfer is not None and (
        transfer.has_connector("HiSparseConnector")
        if hasattr(transfer, "has_connector")
        else getattr(transfer, "kv_connector", None) == "HiSparseConnector"
    )
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    return (
        has_hisparse
        and getattr(layout, "is_block_outermost", False)
        and not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager
    )


def _split_baseline_groups(
    layer_configs: dict[str, KVCacheLayerConfig],
    baseline: list[KVCacheGroup],
) -> tuple[list[KVCacheGroup], dict[str, KVCacheLayerConfig], bool] | None:
    """Separate non-draft groups from baseline and extract resolved regroupable draft layers."""
    draft_names = {name for name, layer in layer_configs.items() if layer.is_draft}
    if len(draft_names) < 2:
        return None

    non_draft_groups: list[KVCacheGroup] = []
    draft_groups: list[KVCacheGroup] = []
    draft_layers: dict[str, KVCacheLayerConfig] = {}
    for group in baseline:
        if draft_names.isdisjoint(group.kv_cache_specs):
            non_draft_groups.append(group)
            continue
        if group.host_resident or group.role is not KVCacheGroupRole.DEFAULT:
            return None
        if not draft_names.issuperset(group.kv_cache_specs):
            return None
        draft_groups.append(group)
        for name, spec in group.kv_cache_specs.items():
            draft_layers[name] = replace(layer_configs[name], spec=spec, manager_config=group.manager_config)

    if not draft_groups or draft_layers.keys() != draft_names:
        return None
    enable_kv_transfer = draft_groups[0].enable_kv_transfer
    if any(group.enable_kv_transfer != enable_kv_transfer for group in draft_groups):
        return None
    return non_draft_groups, draft_layers, enable_kv_transfer


def _pick_best_draft_groups(
    vllm_config: VllmConfig,
    baseline: list[KVCacheGroup],
    non_draft_groups: list[KVCacheGroup],
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
    builder: kv_cache_planning.KVCacheConfigBuilder | None = None,
) -> list[KVCacheGroup] | None:
    """Score candidate draft groupings via Core and return the cheapest valid regrouping."""
    # C8 retains its bound pages; dense indexers require a whole-page shared stride.
    indexer_pages = {
        spec.page_size_bytes
        for group in baseline
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
        for spec in group.kv_cache_specs.values()
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not spec.cache_sparse_li_c8
    }
    baseline_cost = _hisparse_device_cost(vllm_config, baseline, builder=builder)
    candidates = (
        _uniform_candidates(non_draft_groups, draft_layers, enable_kv_transfer)
        if _are_uniform_draft_layers(draft_layers)
        else _non_uniform_candidates(draft_layers, enable_kv_transfer)
    )

    baseline_bytes = baseline_cost[0]
    best_cost = baseline_cost
    best_groups: list[KVCacheGroup] | None = None
    for candidate in candidates:
        cost = _hisparse_device_cost(vllm_config, [*non_draft_groups, *candidate], builder=builder)
        if _is_better_cost(cost, baseline_bytes, best_cost, indexer_pages):
            best_cost = cost
            best_groups = candidate
    return best_groups


def _are_uniform_draft_layers(draft_layers: dict[str, KVCacheLayerConfig]) -> bool:
    sample = next(iter(draft_layers.values()))
    return all(
        layer.manager_config == sample.manager_config
        and layer.spec.block_size == sample.spec.block_size
        and layer.spec.dcp_sharded == sample.spec.dcp_sharded
        and layer.spec.page_size_bytes == sample.spec.page_size_bytes
        for layer in draft_layers.values()
    )


def _is_better_cost(
    cost: tuple[int, int],
    baseline_bytes: int,
    best_cost: tuple[int, int],
    indexer_pages: set[int],
) -> bool:
    device_bytes, stride = cost
    # Never regroup unless device KV bytes per request strictly drop below baseline.
    if device_bytes >= baseline_bytes:
        return False
    if cost >= best_cost:
        return False
    return not any(stride % page for page in indexer_pages)


def _uniform_candidates(
    non_draft_groups: list[KVCacheGroup],
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
) -> list[list[KVCacheGroup]]:
    """Generate equal-slice candidate groupings for uniform draft layers."""
    fixed_page_bytes = max((group.page_size_bytes for group in non_draft_groups if not group.host_resident), default=0)
    unit_bytes = next(iter(draft_layers.values())).spec.page_size_bytes
    n = len(draft_layers)
    # Grouping fewer than fixed_page_bytes // unit_bytes layers keeps the same stride but needs more blocks.
    min_per_group = min(n, max(1, fixed_page_bytes // unit_bytes))
    items = list(draft_layers.items())
    return [
        [
            KVCacheGroup.from_layers(dict(items[i : i + per_group]), enable_kv_transfer=enable_kv_transfer)
            for i in range(0, n, per_group)
        ]
        for per_group in range(min_per_group, n + 1)
    ]


def _non_uniform_candidates(
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
) -> list[list[KVCacheGroup]]:
    """Generate fully-split and one-group-per-compatible-bucket candidates for non-uniform draft layers."""
    buckets: dict[tuple, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer in draft_layers.items():
        buckets[(layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded)][name] = layer
    return [
        [
            KVCacheGroup.from_layers({name: layer}, enable_kv_transfer=enable_kv_transfer)
            for name, layer in draft_layers.items()
        ],
        [KVCacheGroup.from_layers(layers, enable_kv_transfer=enable_kv_transfer) for layers in buckets.values()],
    ]
