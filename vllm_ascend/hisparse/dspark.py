# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Draft cache grouping optimization for DSpark."""

import math
from collections import defaultdict
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheGroupRole, KVCacheLayerConfig

from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec


def select_hisparse_groups_for_dspark(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    baseline: list[KVCacheGroup],
) -> list[KVCacheGroup]:
    """Regroup draft layers when doing so saves device bytes per request."""
    if not _supports_hisparse_dspark_regrouping(vllm_config):
        return baseline

    split = _split_baseline_groups(layer_configs, baseline)
    if split is None:
        return baseline
    non_draft_groups, draft_layers, enable_kv_transfer = split

    best_draft_groups = _pick_best_draft_groups(
        vllm_config, baseline, non_draft_groups, draft_layers, enable_kv_transfer
    )
    if best_draft_groups is None:
        return baseline
    return [*non_draft_groups, *best_draft_groups]


def _hisparse_device_cost(vllm_config: VllmConfig, groups: list[KVCacheGroup]) -> tuple[int, int]:
    """Return the estimated device bytes per request and the shared block stride."""
    stride = _pool_bytes_per_block(vllm_config, groups)
    blocks = sum(group.max_allocated_blocks_per_request(vllm_config) for group in groups if not group.host_resident)
    return stride * blocks, stride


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
) -> list[KVCacheGroup] | None:
    """Dispatch to uniform exact search or non-uniform candidate selection."""
    # C8 retains its bound pages; dense indexers require a whole-page shared stride.
    indexer_pages = {
        spec.page_size_bytes
        for group in baseline
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
        for spec in group.kv_cache_specs.values()
        if isinstance(spec, AscendSFAIndexerCacheSpec) and not spec.cache_sparse_li_c8
    }
    baseline_cost = _hisparse_device_cost(vllm_config, baseline)

    if _are_uniform_draft_layers(draft_layers):
        return _pick_uniform_draft_groups(
            vllm_config, non_draft_groups, draft_layers, enable_kv_transfer, indexer_pages, baseline_cost
        )
    return _pick_non_uniform_draft_groups(
        vllm_config, non_draft_groups, draft_layers, enable_kv_transfer, indexer_pages, baseline_cost
    )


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


def _pick_uniform_draft_groups(
    vllm_config: VllmConfig,
    non_draft_groups: list[KVCacheGroup],
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
    indexer_pages: set[int],
    baseline_cost: tuple[int, int],
) -> list[KVCacheGroup] | None:
    """Exact O(n) search over group size when all draft layers share identical specs."""
    fixed_page_bytes = 0
    fixed_blocks = 0
    alignments = [layer.spec.get_block_stride_alignment() for layer in draft_layers.values()]
    for group in non_draft_groups:
        if not group.host_resident:
            fixed_page_bytes = max(fixed_page_bytes, group.page_size_bytes)
            fixed_blocks += group.max_allocated_blocks_per_request(vllm_config)
            alignments.extend(spec.get_block_stride_alignment() for spec in group.kv_cache_specs.values())

    stride_alignment = math.lcm(*alignments)
    sample = next(iter(draft_layers.values()))
    unit_bytes = sample.spec.page_size_bytes
    blocks_per_group = sample.manager_cls.max_allocated_blocks_per_request(
        sample.manager_config, sample.spec.block_size, sample.spec.dcp_sharded, vllm_config
    )
    n = len(draft_layers)
    # Grouping fewer than fixed_page_bytes // unit_bytes layers keeps the same stride but needs more blocks.
    min_per_group = min(n, max(1, fixed_page_bytes // unit_bytes))

    baseline_bytes = baseline_cost[0]
    best_cost = baseline_cost
    best_per_group: int | None = None
    for per_group in range(min_per_group, n + 1):
        num_groups = (n + per_group - 1) // per_group
        stride = round_up(max(fixed_page_bytes, per_group * unit_bytes), stride_alignment)
        device_bytes = stride * (fixed_blocks + num_groups * blocks_per_group)
        cost = (device_bytes, stride)
        if _is_better_cost(cost, baseline_bytes, best_cost, indexer_pages):
            best_cost = cost
            best_per_group = per_group

    if best_per_group is None:
        return None
    items = list(draft_layers.items())
    return [
        KVCacheGroup.from_layers(dict(items[i : i + best_per_group]), enable_kv_transfer=enable_kv_transfer)
        for i in range(0, n, best_per_group)
    ]


def _pick_non_uniform_draft_groups(
    vllm_config: VllmConfig,
    non_draft_groups: list[KVCacheGroup],
    draft_layers: dict[str, KVCacheLayerConfig],
    enable_kv_transfer: bool,
    indexer_pages: set[int],
    baseline_cost: tuple[int, int],
) -> list[KVCacheGroup] | None:
    """Compare fully-split vs one-group-per-compatible-bucket for non-uniform draft layers."""
    buckets: dict[tuple, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer in draft_layers.items():
        buckets[(layer.manager_config, layer.spec.block_size, layer.spec.dcp_sharded)][name] = layer

    candidates = [
        [
            KVCacheGroup.from_layers({name: layer}, enable_kv_transfer=enable_kv_transfer)
            for name, layer in draft_layers.items()
        ],
        [KVCacheGroup.from_layers(layers, enable_kv_transfer=enable_kv_transfer) for layers in buckets.values()],
    ]
    baseline_bytes = baseline_cost[0]
    best_cost = baseline_cost
    best_groups: list[KVCacheGroup] | None = None
    for candidate in candidates:
        cost = _hisparse_device_cost(vllm_config, [*non_draft_groups, *candidate])
        if _is_better_cost(cost, baseline_bytes, best_cost, indexer_pages):
            best_cost = cost
            best_groups = candidate
    return best_groups
