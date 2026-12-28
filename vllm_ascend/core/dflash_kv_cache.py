# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MXFP8 DFlash split allocation adapted from vllm-ascend #28423.

The target and full draft share IDs but use different kernel views.
Window IDs are local to a smaller pool with independent admission.
"""

from collections import defaultdict
from dataclasses import dataclass, fields, replace
from math import gcd, lcm

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec


class SplitWindowManager(DFlashSlidingWindowManager):
    """Use a private pool but keep the native DFlash tail and recycling rules."""

    def __init__(self, kv_cache_group, *, block_pool, **kwargs):
        if kwargs["enable_caching"] or kv_cache_group.window_blocks < 2:
            raise ValueError("Split DFlash windows require uncached decode and a materialized pool")
        self.main_capacity = block_pool.num_gpu_blocks
        self.zero_offset = kv_cache_group.zero_offset
        pool = BlockPool(kv_cache_group.window_blocks, False, kv_cache_group.block_size)
        super().__init__(kv_cache_group, block_pool=pool, **kwargs)

    def _main_charge(self, need):
        # Core sums manager charges against the main pool. A window shortage
        # must fail admission even if every main block happens to be free.
        return 0 if need <= self.block_pool.get_num_free_blocks() else self.main_capacity + 1

    def get_num_blocks_to_reserve(self, request_id, num_tokens):
        return self._main_charge(super().get_num_blocks_to_reserve(request_id, num_tokens))

    def get_num_blocks_to_allocate(self, *args, **kwargs):
        return self._main_charge(super().get_num_blocks_to_allocate(*args, **kwargs))

    def take_new_block_ids(self):
        # Only the flat zeroing queue needs tagged IDs. Attention uses local IDs.
        return [self.zero_offset + bid for bid in super().take_new_block_ids()]


@dataclass
class SplitWindowGroup(KVCacheGroup):
    split_window = True
    window_blocks: int = 0
    zero_offset: int = 0


@dataclass
class SplitCacheConfig(KVCacheConfig):
    window_blocks: int = 0
    window_layers: frozenset[str] = frozenset()

    def num_blocks_of(self, tensor):
        if not self.window_layers.isdisjoint(tensor.layers):
            return self.window_blocks
        return super().num_blocks_of(tensor)


class SplitFreeRouter:
    """Route the scheduler's deferred frees only after its async fence fires."""

    def __init__(self, main, window):
        self.main = main
        self.window = window

    def __getattr__(self, name):
        return getattr(self.main, name)

    def free_blocks(self, blocks):
        main, window = [], []
        for block in blocks:
            bid = block.block_id
            # Block numbers overlap, so identify the owner by object identity.
            if 0 <= bid < len(self.window.blocks) and self.window.blocks[bid] is block:
                window.append(block)
            else:
                main.append(block)
        if main:
            self.main.free_blocks(main)
        if window:
            self.window.free_blocks(window)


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


def _bytes_per_block(groups: list[KVCacheGroup]) -> int:
    return sum(max(g.page_size_bytes for g in pool) for pool in _pools_by_page_size(groups))


def share_full_block_table(config, groups, layers, *, window_span=640):
    """Retain the group budget while sharing dense draft and target block IDs."""
    if len(groups) != 6 or config.cache_config.enable_prefix_caching:
        return groups
    original = groups
    targets = _target_specs(config, groups, layers)
    if not targets:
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
    page = round_up(max(s.real_page_size_bytes for s in targets), lcm(4096, *map(_target_alignment, targets)))
    if page > sample.page_size_bytes:
        return original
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
    # Independent of the full page byte size. Retain the validated logical
    # window span, with the BF16 backend still using its own kernel pages.
    window = windows[0]
    if (
        window_span <= 0
        or span % window_span
        or any(
            not isinstance(spec.block_stride_alignment, MultipleOf) or window_span % spec.block_stride_alignment.base
            for spec in window.kv_cache_specs.values()
        )
    ):
        return original
    windows = [
        replace(
            window,
            block_size=window_span,
            kv_cache_specs={
                n: replace(spec, block_size=window_span, page_size_padded=None)
                for n, spec in window.kv_cache_specs.items()
            },
        )
    ]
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
    if [g.block_size for g in result] != [133120] * 4 + [2560, window_span]:
        return original
    sw = result[-1]
    result[-1] = SplitWindowGroup(**{f.name: getattr(sw, f.name) for f in fields(KVCacheGroup) if f.init})
    return result


def split_cost(config, groups):
    """Return bytes and block counts for each region, including its null page."""
    if not groups or not getattr(groups[-1], "split_window", False):
        return None
    rows = config.scheduler_config.max_num_seqs
    main = 1 + rows * sum(g.max_allocated_blocks_per_request(config) for g in groups[:-1])
    window = 1 + rows * groups[-1].max_allocated_blocks_per_request(config)
    return _bytes_per_block(groups[:-1]), _bytes_per_block(groups[-1:]), main, window
