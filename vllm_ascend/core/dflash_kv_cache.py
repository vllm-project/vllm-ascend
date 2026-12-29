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


def _combine(groups: list[KVCacheGroup]) -> KVCacheGroup | None:
    """Combine only layers with identical manager, transfer and sharding policies."""
    if not groups:
        return None
    first = groups[0]
    specs = {}
    for group in groups:
        if replace(group, kv_cache_specs=first.kv_cache_specs) != first or specs.keys() & group.kv_cache_specs.keys():
            return None
        specs.update(group.kv_cache_specs)
    return replace(first, kv_cache_specs=specs)


def _kernel_unit(specs) -> int | None:
    alignments = [s.block_stride_alignment for s in specs]
    if not alignments or not all(isinstance(a, MultipleOf) and a.base > 0 for a in alignments):
        return None
    return lcm(*(a.base for a in alignments))


def _compact_full(full: KVCacheGroup, states: KVCacheGroup, layers) -> tuple[KVCacheGroup, int] | None:
    """Fit complete QFA kernel pages alongside the largest state, leaving BF16 unpadded."""
    specs = full.kv_cache_specs
    target = {s for n, s in specs.items() if not layers[n].is_draft}
    unit = _kernel_unit(specs.values())
    if len(target) != 1 or not unit or not any(layers[n].is_draft for n in specs):
        return None
    sample = next(iter(target))
    state_specs = set(states.kv_cache_specs.values())
    if any(s.page_size_bytes != sample.page_size_bytes for s in state_specs):
        return None
    packet = replace(sample, block_size=unit, page_size_padded=None).real_page_size_bytes
    if not packet:
        return None
    alignment = lcm(packet, *map(_target_alignment, state_specs))
    page = round_up(max(s.real_page_size_bytes for s in state_specs | target), alignment)
    if page > sample.page_size_bytes:
        return None
    span = page // packet * unit
    resized = {}
    for name, spec in specs.items():
        draft = layers[name].is_draft
        raw = replace(spec, block_size=span, page_size_padded=None)
        stride = raw.real_page_size_bytes if draft else page
        if raw.real_page_size_bytes > stride or stride % raw.get_block_stride_alignment():
            return None
        if not draft and stride % _target_alignment(raw):
            return None
        resized[name] = replace(raw, page_size_padded=None if draft else page)
    return replace(full, block_size=span, kv_cache_specs=resized), page


def _resize_window(window: KVCacheGroup, full_span: int, page: int, window_span: int | None) -> SplitWindowGroup | None:
    """Choose the largest aligned divisor that fits one target page per layer."""
    specs = window.kv_cache_specs
    unit = _kernel_unit(specs.values())
    if not unit or full_span % unit or any(not s.real_page_size_bytes for s in specs.values()):
        return None
    if window_span is None:
        limit = min(page * s.block_size // s.real_page_size_bytes for s in specs.values())
        limit = min(limit, window.block_size, full_span)
        window_span = next((n for n in range(limit // unit * unit, 0, -unit) if full_span % n == 0), 0)
    if window_span <= 0 or full_span % window_span or window_span % unit:
        return None
    resized = {n: replace(s, block_size=window_span, page_size_padded=None) for n, s in specs.items()}
    if any(
        s.real_page_size_bytes > page or s.real_page_size_bytes % s.get_block_stride_alignment()
        for s in resized.values()
    ):
        return None
    window = replace(window, block_size=window_span, kv_cache_specs=resized)
    return SplitWindowGroup(**{f.name: getattr(window, f.name) for f in fields(KVCacheGroup) if f.init})


def share_full_block_table(config, groups, layers, *, window_span=None):
    """Derive both pool layouts from the incoming specs or keep the native plan intact."""
    if not _supports_dflash_pools(config) or config.cache_config.enable_prefix_caching:
        return groups
    states, full, windows = [], [], []
    for group in groups:
        specs = group.kv_cache_specs
        if not specs or group.host_resident:
            return groups
        if all(isinstance(s, MambaSpec) and not layers[n].is_draft for n, s in specs.items()):
            states.append(group)
        elif group.manager_cls is DFlashSlidingWindowManager and all(
            isinstance(s, SlidingWindowSpec) and layers[n].is_draft and s.dtype == torch.bfloat16
            for n, s in specs.items()
        ):
            windows.append(group)
        elif issubclass(group.manager_cls, FullAttentionManager) and all(
            isinstance(s, FullAttentionSpec)
            and s.dtype == (torch.bfloat16 if layers[n].is_draft else torch.float8_e4m3fn)
            for n, s in specs.items()
        ):
            full.append(group)
        else:
            return groups
    state, dense, window = _combine(states), _combine(full), _combine(windows)
    if state is None or dense is None or window is None:
        return groups
    plan = _compact_full(dense, state, layers)
    if plan is None:
        return groups
    merged, page = plan
    split = _resize_window(window, merged.block_size, page, window_span)
    if split is None:
        return groups

    # Each state group can reuse the full width of the target pool. More
    # groups beyond this point consume extra block IDs without saving bytes.
    width = sum(not layers[n].is_draft for n in dense.layer_names)
    items = [(n, replace(s, page_size_padded=page)) for n, s in state.kv_cache_specs.items()]
    result = [replace(state, kv_cache_specs=dict(items[i : i + width])) for i in range(0, len(items), width)]
    result.extend([merged, split])
    return result


def split_cost(config, groups):
    """Return bytes and block counts for each region, including its null page."""
    if not groups or not getattr(groups[-1], "split_window", False):
        return None
    rows = config.scheduler_config.max_num_seqs
    main = 1 + rows * sum(g.max_allocated_blocks_per_request(config) for g in groups[:-1])
    window = 1 + rows * groups[-1].max_allocated_blocks_per_request(config)
    return _bytes_per_block(groups[:-1]), _bytes_per_block(groups[-1:]), main, window
