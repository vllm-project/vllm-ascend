# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Plan storage for draft layers without changing block-table ownership.

Replicated drafts get a separate region per dense group. With LBHNC, a wide
BF16 draft can pad every INT8 QFA/GDN page from ~2.28 to 9 MiB (TP2). Grouping
physical pages by size keeps the full draft separate while window layers can
reuse target slots at distinct IDs issued by the same BlockPool.

Mooncake needs LBHNC for split kernel pages across unequal TP ranks.
TODO: Remove compaction when upstream separates the draft pool or Ascend
supports large BLHNC kernel blocks for disaggregated serving.
"""

from collections import defaultdict
from dataclasses import replace
from math import gcd, lcm

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import _largest_divisor_at_most, _pool_bytes_per_block
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, KVQuantMode, MambaSpec, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.utils import is_qfa_int8_kv_quant


def _get_native_replicated_draft_pools(groups):
    """Reserve a disjoint backing region for each replicated dense draft group."""
    if not any(issubclass(group.manager_cls, MambaManager) for group in groups):
        return None
    target_groups = []
    draft_pools = []
    for group in groups:
        if (
            not group.dcp_sharded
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


def get_native_draft_pools(config: VllmConfig, groups: list[KVCacheGroup]) -> list[list[KVCacheGroup]] | None:
    """Select the same physical pools for byte accounting and tensor placement."""
    if (pools := _get_native_replicated_draft_pools(groups)) is not None:
        return pools

    target = _compact_target_layout(config, groups)
    if target is None:
        return None
    specs, page = target
    # Mixed page sizes alone do not identify a compacted layout.
    if any(s.page_size_padded != page for s in specs):
        return None
    pools = _pools_by_page_size(groups)
    return pools if len(pools) > 1 else None


def _pools_by_page_size(groups: list[KVCacheGroup]) -> list[list[KVCacheGroup]]:
    """Project groups for physical placement only. The scheduler keeps the original groups."""
    pools: dict[int, list[KVCacheGroup]] = defaultdict(list)
    for group in groups:
        by_page: dict[int, dict[str, KVCacheSpec]] = defaultdict(dict)
        for name, spec in group.kv_cache_specs.items():
            by_page[spec.page_size_bytes][name] = spec
        for page, specs in by_page.items():
            pools[page].append(group if len(by_page) == 1 else replace(group, kv_cache_specs=specs))
    return list(pools.values())


def _supports_page_compaction(config: VllmConfig) -> bool:
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != "dflash" or not is_qfa_int8_kv_quant(config):
        return False
    if config.cache_config.get_resolved_kv_cache_layout() is not KVCacheLayout.LBHNC:
        return False
    # Only the default hybrid planner gives the draft window an independent block table.
    if config.model_config.supports_kv_cache_grouping or config.scheduler_config.disable_hybrid_kv_cache_manager:
        return False
    # All slots must be local to one stage, with no context or KV layer sharding.
    parallel = config.parallel_config
    if parallel.pipeline_parallel_size != 1 or KVPPConfig.from_vllm_config(config).size != 1:
        return False
    if parallel.prefill_context_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
        return False

    # These workers align different window spans using the peers' kernel block sizes.
    transfer = config.kv_transfer_config
    return transfer is None or (
        transfer.kv_connector in ("MooncakeConnectorV2", "MooncakePullConnector", "MooncakePushConnector")
        and transfer.kv_connector_module_path is None
        and not transfer.get_from_extra_config("use_layerwise", False)
    )


def _compact_target_layout(config: VllmConfig, groups: list[KVCacheGroup]) -> tuple[set[KVCacheSpec], int] | None:
    """Derive the target stride from the unpadded specs, including after worker projection."""
    if not _supports_page_compaction(config) or not any(issubclass(g.manager_cls, MambaManager) for g in groups):
        return None
    states: set[KVCacheSpec] = set()
    attention: set[KVCacheSpec] = set()
    has_draft = False
    for spec in (s for g in groups for s in g.kv_cache_specs.values()):
        if isinstance(spec, MambaSpec) and spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN:
            states.add(spec)
        elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)) and spec.is_draft:
            if not spec.dcp_sharded or spec.dtype != torch.bfloat16:
                return None
            has_draft = True
        elif (
            isinstance(spec, FullAttentionSpec)
            and spec.dcp_sharded
            and spec.dtype == torch.int8
            and spec.kv_quant_mode == KVQuantMode.CUSTOM
            and spec.head_size_v == spec.head_size
            and spec.state_content_bytes == 2 * spec.head_size + torch.float32.itemsize
        ):
            attention.add(spec)
        else:
            return None
    if not (states and attention and has_draft):
        return None
    targets = states | attention
    alignment = lcm(*map(_target_alignment, targets))
    return targets, round_up(max(s.unpadded_page_size_bytes for s in targets), alignment)


def _target_alignment(spec: KVCacheSpec) -> int:
    if isinstance(spec, MambaSpec):
        # v0.35 aligns states, newer vLLM aligns individual components.
        return lcm(
            spec.get_block_stride_alignment(),
            getattr(spec, "state_alignment", 1),
            getattr(spec, "component_alignment", 1),
        )
    alignment = spec.block_stride_alignment
    if isinstance(alignment, MultipleOf):
        # Each QFA kernel page starts on an FP32 K-descale boundary.
        return (spec.block_size // gcd(spec.block_size, alignment.base)) * torch.float32.itemsize
    return spec.get_block_stride_alignment()


def _resize_window(group: KVCacheGroup, target_bytes: int, prefix_unit: int | None) -> KVCacheGroup:
    """Keep a whole number of kernel pages and preserve the scheduler block size."""
    if not issubclass(group.manager_cls, DFlashSlidingWindowManager) or not group.kv_cache_specs:
        return group
    kernels: dict[SlidingWindowSpec, int] = {}
    for spec in group.kv_cache_specs.values():
        if not isinstance(spec, SlidingWindowSpec) or not isinstance(spec.block_stride_alignment, MultipleOf):
            return group
        kernels[spec] = spec.block_stride_alignment.base

    # All layers share a block table. Fit the widest page and respect every kernel boundary.
    unit = lcm(prefix_unit or 1, *kernels.values())
    if group.block_size % unit:
        return group
    capacity = target_bytes * group.block_size // max(s.unpadded_page_size_bytes for s in kernels)
    span = unit * _largest_divisor_at_most(group.block_size // unit, max(1, capacity // unit))
    resized: dict[KVCacheSpec, KVCacheSpec] = {}
    for original, kernel in kernels.items():
        window = replace(original, block_size=span, page_size_padded=None)
        # Each kernel page in a shared slot must start on a whole element.
        alignment = span // kernel * window.dtype.itemsize
        if window.unpadded_page_size_bytes <= target_bytes and target_bytes % alignment == 0:
            window = replace(window, page_size_padded=target_bytes)
        resized[original] = window
    specs = {name: resized[spec] for name, spec in group.kv_cache_specs.items()}
    return replace(group, block_size=span, kv_cache_specs=specs)


def compact_draft_pages(config: VllmConfig, groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    """Reduce uniform padding only when the original token span costs fewer bytes."""
    target = _compact_target_layout(config, groups)
    if target is None:
        return groups
    targets, target_bytes = target
    pages = {s.page_size_bytes for group in groups for s in group.kv_cache_specs.values()}
    if len(pages) != 1 or target_bytes >= pages.pop():
        return groups

    padded = {spec: replace(spec, page_size_padded=target_bytes) for spec in targets}
    unsplit = [
        replace(group, kv_cache_specs={name: padded.get(s, s) for name, s in group.kv_cache_specs.items()})
        for group in groups
    ]
    split = [_resize_window(g, target_bytes, config.cache_config.prefix_match_unit) for g in unsplit]
    # If short SWA blocks cost too many IDs, try compacting only the target.
    native_cost = len(groups) * _pool_bytes_per_block(config, groups)
    for layout in (split, unsplit):
        if any(s.page_size_bytes % s.get_block_stride_alignment() for g in layout for s in g.kv_cache_specs.values()):
            continue
        # Compare the IDs needed to cover one original block in each group.
        ids = sum(old.block_size // new.block_size for old, new in zip(groups, layout, strict=True))
        size = sum(_pool_bytes_per_block(config, pool) for pool in _pools_by_page_size(layout))
        if ids * size < native_cost:
            return layout
    return groups
