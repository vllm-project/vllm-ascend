# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MXFP8 DFlash split allocation adapted from vllm-ascend #28423.

The target and full draft share IDs but use different kernel views.
Window IDs are local to a smaller pool with independent admission.
"""

from collections import defaultdict
from dataclasses import replace
from math import gcd, lcm

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec


def _supports_dflash_pools(config: VllmConfig) -> bool:
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != "dflash" or config.cache_config.cache_dtype != "mxfp8":
        return False
    if config.cache_config.get_resolved_kv_cache_layout() is not KVCacheLayout.LBHNC:
        return False
    if config.scheduler_config.disable_hybrid_kv_cache_manager:
        return False
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
        KVPPConfig.from_vllm_config(config).size,
    ) != (1, 1, 1, 1):
        return False

    # These workers align different window spans using the peers' kernel block sizes.
    transfer = config.kv_transfer_config
    return transfer is None or (
        transfer.kv_connector in ("MooncakeConnectorV2", "MooncakePullConnector", "MooncakePushConnector")
        and getattr(transfer, "kv_connector_module_path", None) is None
        and not transfer.get_from_extra_config("use_layerwise", False)
    )


def _target_specs(config: VllmConfig, groups: list[KVCacheGroup], layers=None) -> set[KVCacheSpec] | None:
    """Recognize the same QFA/state and draft layout before and after compaction."""
    if not _supports_dflash_pools(config):
        return None
    states: set[KVCacheSpec] = set()
    attention: set[KVCacheSpec] = set()
    has_draft = False
    for name, spec in ((n, s) for g in groups for n, s in g.kv_cache_specs.items()):
        if isinstance(spec, MambaSpec):
            states.add(spec)
        elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)) and (
            layers[name].is_draft if layers is not None else spec.dtype == torch.bfloat16
        ):
            if spec.dtype != torch.bfloat16:
                return None
            has_draft = True
        elif isinstance(spec, FullAttentionSpec) and spec.dtype == torch.float8_e4m3fn:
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
    specs = set(group.kv_cache_specs.values())
    if len(specs) != 1:
        return group
    spec = specs.pop()
    if not isinstance(spec, SlidingWindowSpec) or not isinstance(spec.block_stride_alignment, MultipleOf):
        return group
    # A sub-kernel hash unit can only be a partial hit. Keep it as an
    # alignment constraint and let vLLM validate the final manager's support.
    kernel = spec.block_stride_alignment.base
    unit = lcm(kernel, prefix_unit or 1)
    limit = min(group.block_size, target_bytes * group.block_size // spec.real_page_size_bytes)
    if prefix_unit is not None and prefix_unit >= kernel:
        limit = prefix_unit
    for span in range(limit // unit * unit, 0, -unit):
        if group.block_size % span == 0:
            resized = replace(spec, block_size=span, page_size_padded=None)
            # Pad only the window to join the uniform target pool. Each kernel
            # page must still start on a whole BF16 element after the split.
            kernel_pages = span // kernel
            if (
                resized.real_page_size_bytes <= target_bytes
                and target_bytes % (kernel_pages * spec.dtype.itemsize) == 0
            ):
                resized = replace(resized, page_size_padded=target_bytes)
            return replace(group, block_size=span, kv_cache_specs=dict.fromkeys(group.layer_names, resized))
    return group


def _bytes_per_block(groups: list[KVCacheGroup]) -> int:
    return sum(max(g.page_size_bytes for g in pool) for pool in _pools_by_page_size(groups))


def compact_dflash_pages(config: VllmConfig, groups: list[KVCacheGroup], layers) -> list[KVCacheGroup]:
    targets = _target_specs(config, groups, layers)
    if not targets:
        return groups
    pages = {s.page_size_bytes for group in groups for s in group.kv_cache_specs.values()}
    target_bytes = round_up(max(s.real_page_size_bytes for s in targets), lcm(4096, *map(_target_alignment, targets)))
    if len(pages) != 1 or target_bytes >= pages.pop():
        return groups

    padded = {spec: replace(spec, page_size_padded=target_bytes) for spec in targets}
    prefix_unit = getattr(config.cache_config, "prefix_match_unit", None)
    compact = []
    for group in groups:
        if issubclass(group.manager_cls, DFlashSlidingWindowManager):
            group = _resize_window(group, target_bytes, prefix_unit)
        else:
            layers = {name: padded.get(spec, spec) for name, spec in group.kv_cache_specs.items()}
            group = replace(group, kv_cache_specs=layers)
        if any(s.page_size_bytes % s.get_block_stride_alignment() for s in group.kv_cache_specs.values()):
            return groups
        compact.append(group)

    # A separate full draft region may cost more than padding on small models.
    size = _bytes_per_block(compact)
    if prefix_unit is not None:
        # Compare the block IDs needed to cover one original block per group.
        # Very short windows can erase the savings from smaller pages.
        unsplit = compact.copy()
        blocks = len(groups)
        for i, (old, new) in enumerate(zip(groups, compact)):
            if prefix_unit < new.block_size < old.block_size:
                unsplit[i] = old
                blocks += old.block_size // new.block_size - 1
        if blocks > len(groups):
            unsplit_size = _bytes_per_block(unsplit)
            if blocks * size >= len(groups) * unsplit_size:
                compact, size = unsplit, unsplit_size
    return compact if size < max(g.page_size_bytes for g in groups) else groups


def share_full_block_table(config, groups, layers):
    """Retain the group budget while sharing dense draft and target block IDs."""
    if len(groups) != 6 or config.cache_config.enable_prefix_caching:
        return groups
    original = groups
    groups = compact_dflash_pages(config, groups, layers)
    if not get_dflash_pools(config, groups) or config.cache_config.enable_prefix_caching:
        return original
    states = [g for g in groups if all(isinstance(s, MambaSpec) for s in g.kv_cache_specs.values())]
    full = [g for g in groups if issubclass(g.manager_cls, FullAttentionManager)]
    windows = [g for g in groups if g.manager_cls is DFlashSlidingWindowManager]
    if len(full) != 2 or len(states) + len(windows) + 2 != len(groups) or not states:
        return original
    target, draft = sorted(full, key=lambda g: layers[g.layer_names[0]].is_draft)
    if target.manager_config != draft.manager_config or target.dcp_sharded != draft.dcp_sharded:
        return original
    if len(states) != 3 or len(windows) != 1 or not all(layers[n].is_draft for n in draft.layer_names):
        return original
    if not all(g.manager_config == states[0].manager_config and g.block_size == states[0].block_size for g in states):
        return original
    sample = next(iter(target.kv_cache_specs.values()))
    page = sample.page_size_bytes
    unit = lcm(512, 128)
    span = (page * sample.block_size // sample.real_page_size_bytes) // unit * unit
    if span < unit:
        return original
    while span >= target.block_size:
        revised = {n: replace(s, block_size=span, page_size_padded=None) for n, s in target.kv_cache_specs.items()}
        if all(s.real_page_size_bytes <= page and page % s.get_block_stride_alignment() == 0 for s in revised.values()):
            break
        span -= unit
    else:
        return original
    combined = {n: replace(s, page_size_padded=page) for n, s in revised.items()}
    combined.update({n: replace(s, block_size=span, page_size_padded=None) for n, s in draft.kv_cache_specs.items()})
    merged = replace(target, kv_cache_specs=combined, block_size=span)
    states = [
        replace(g, kv_cache_specs={n: replace(s, page_size_padded=page) for n, s in g.kv_cache_specs.items()})
        for g in states
    ]
    # Apply the PR window rule to the new full span, not the old 1536-token span.
    resized = []
    for g in windows:
        win = replace(
            g,
            block_size=span,
            kv_cache_specs={n: replace(s, block_size=span, page_size_padded=None) for n, s in g.kv_cache_specs.items()},
        )
        win = _resize_window(win, page, None)
        if win.block_size >= span or not all(s.page_size_bytes == page for s in win.kv_cache_specs.values()):
            return original
        resized.append(win)
    windows = resized
    names = [(n, s) for g in states for n, s in g.kv_cache_specs.items()]
    count = len(states) + 1
    q, r = divmod(len(names), count)
    if not q:
        return original
    result = []
    offset = 0
    for i in range(count):
        end = offset + q + (i < r)
        result.append(replace(states[0], kv_cache_specs=dict(names[offset:end])))
        offset = end
    result.extend([merged, *windows])
    assert len(result) == len(groups) and sorted(n for g in result for n in g.layer_names) == sorted(
        n for g in groups for n in g.layer_names
    )
    # Restrict this draft to the geometry covered by the allocation replay.
    if [g.block_size for g in result] != [133120] * 4 + [2560, 640]:
        return original
    sw = result[-1]
    result[-1] = replace(
        sw,
        split_window=True,
        kv_cache_specs={k: replace(spec, page_size_padded=None) for k, spec in sw.kv_cache_specs.items()},
    )
    return result


def split_cost(config, groups):
    """Return bytes and block counts for each region, including its null page."""
    if not groups or not getattr(groups[-1], "split_window", False):
        return None
    rows = config.scheduler_config.max_num_seqs
    main = 1 + rows * sum(g.max_allocated_blocks_per_request(config) for g in groups[:-1])
    window = 1 + rows * groups[-1].max_allocated_blocks_per_request(config)
    return _bytes_per_block(groups[:-1]), _bytes_per_block(groups[-1:]), main, window
