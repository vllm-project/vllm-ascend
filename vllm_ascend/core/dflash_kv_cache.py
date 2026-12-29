# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Keep BF16 DFlash pages from inflating the INT8 QFA/GDN cache.

Mooncake needs LBHNC for split kernel pages across unequal TP ranks. The full
draft shares the target block table and uses separate storage. The sliding
window can reuse target slots because the same BlockPool issues distinct IDs.

TODO: retire this workaround when upstream separates the draft pool or Ascend
supports large kernel blocks with BLHNC and disaggregated serving.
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
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, KVQuantMode, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.utils import is_qfa_int8_kv_quant


def _supports_dflash_pools(config: VllmConfig) -> bool:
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


def _target_specs(config: VllmConfig, groups: list[KVCacheGroup]) -> set[KVCacheSpec] | None:
    """Recognize the same QFA/state and draft layout before and after compaction."""
    if not _supports_dflash_pools(config):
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
            and spec.dtype == torch.int8
            and spec.kv_quant_mode == KVQuantMode.CUSTOM
            and spec.head_size_v == spec.head_size
            and spec.state_content_bytes == 2 * spec.head_size + torch.float32.itemsize
        ):
            attention.add(spec)
        else:
            return None
    targets = states | attention
    if not (states and attention and has_draft) or len({s.page_size_bytes for s in targets}) != 1:
        return None
    return targets


def _pools_by_page_size(groups: list[KVCacheGroup]) -> list[list[KVCacheGroup]]:
    """Project groups for physical placement only. The scheduler keeps the original groups."""
    pools: dict[int, list[KVCacheGroup]] = defaultdict(list)
    for group in groups:
        by_page: dict[int, dict[str, KVCacheSpec]] = defaultdict(dict)
        for name, spec in group.kv_cache_specs.items():
            by_page[spec.page_size_bytes][name] = spec
        for page, specs in by_page.items():
            pools[page].append(replace(group, kv_cache_specs=specs))
    return list(pools.values())


def get_dflash_pools(config: VllmConfig, groups: list[KVCacheGroup]) -> list[list[KVCacheGroup]] | None:
    if not _target_specs(config, groups):
        return None
    pools = _pools_by_page_size(groups)
    return pools if len(pools) > 1 else None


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
    if not issubclass(group.manager_cls, DFlashSlidingWindowManager):
        return group
    specs = set(group.kv_cache_specs.values())
    if len(specs) != 1:
        return group
    spec = specs.pop()
    if not isinstance(spec, SlidingWindowSpec) or not isinstance(spec.block_stride_alignment, MultipleOf):
        return group

    # A block can contain several hash units and must divide the original span.
    kernel = spec.block_stride_alignment.base
    unit = lcm(kernel, prefix_unit or 1)
    if group.block_size % unit:
        return group
    capacity = target_bytes * group.block_size // spec.real_page_size_bytes
    span = unit * _largest_divisor_at_most(group.block_size // unit, max(1, capacity // unit))
    # Each kernel page in a shared slot must start on a whole BF16 element.
    fits = span <= capacity and target_bytes % (span // kernel * spec.dtype.itemsize) == 0
    resized = replace(spec, block_size=span, page_size_padded=target_bytes if fits else None)
    return replace(group, block_size=span, kv_cache_specs=dict.fromkeys(group.layer_names, resized))


def compact_dflash_pages(config: VllmConfig, groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    targets = _target_specs(config, groups)
    if not targets:
        return groups
    pages = {s.page_size_bytes for group in groups for s in group.kv_cache_specs.values()}
    target_bytes = round_up(max(s.real_page_size_bytes for s in targets), lcm(*map(_target_alignment, targets)))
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
