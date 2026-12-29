# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""MXFP8 DFlash split allocation adapted from vllm-ascend #28423.

The target and full draft share IDs but use different kernel views.
Window IDs are local to a smaller pool with independent admission.
"""

from collections import defaultdict
from dataclasses import dataclass, fields, replace
from math import gcd, lcm
from typing import NamedTuple

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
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


class SharedFullGroup(KVCacheGroup):
    """One logical block table with separate QFA and dense kernel views."""

    selects_kernel_blocks_per_attention_group = True


@dataclass
class SplitWindowGroup(KVCacheGroup):
    split_window = True
    window_blocks: int = 0
    zero_offset: int = 0


@dataclass
class SplitCacheConfig(KVCacheConfig):
    window_blocks: int = 0
    window_layers: frozenset[str] = frozenset()

    def kernel_block_scale(self, layer_name: str, tensor_blocks: int) -> int:
        """Translate the local pool's logical block IDs to Mooncake kernel IDs."""
        blocks = self.window_blocks if layer_name in self.window_layers else self.num_blocks
        if blocks <= 0 or tensor_blocks <= 0 or tensor_blocks % blocks:
            raise ValueError(f"Invalid DFlash block count for {layer_name}: {tensor_blocks} over {blocks}")
        return tensor_blocks // blocks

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
    if (
        getattr(speculative, "method", None) != "dflash"
        or config.cache_config.cache_dtype != "mxfp8"
        or config.cache_config.enable_prefix_caching
    ):
        return False
    if config.cache_config.get_resolved_kv_cache_layout() is not KVCacheLayout.LBHNC:
        return False
    # Extensible cache resizing scales only one backing and leaves the window offset stale.
    if getattr(config.cache_config, "enable_extensible_kv_cache", False):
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
        return (spec.block_size // gcd(spec.block_size, alignment.base)) * get_dtype_size(torch.float32)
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
        if replace(group, kv_cache_specs=first.kv_cache_specs) != first:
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
    drafts = {s for n, s in specs.items() if layers[n].is_draft}
    if len(target) != 1 or len(drafts) != 1 or not unit:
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
    return _as_group(SharedFullGroup, full, span, resized), page


def _as_group(cls, group, span, specs):
    fields_by_name = {f.name: getattr(group, f.name) for f in fields(KVCacheGroup) if f.init}
    fields_by_name.update(block_size=span, kv_cache_specs=specs)
    return cls(**fields_by_name)


class SplitCost(NamedTuple):
    """Per-block bytes and pool reservations including both null blocks."""

    main_bytes: int
    window_bytes: int
    main_blocks: int
    window_blocks: int

    @property
    def bytes_per_main_block(self) -> int:
        return self.main_bytes + cdiv(self.window_bytes * self.window_blocks, self.main_blocks)

    def window_count(self, main_blocks: int) -> int:
        return main_blocks * self.window_blocks // self.main_blocks

    def capacity(self, main_blocks: int, rows: int) -> int:
        """Compute complete rows after reserving block zero in each pool."""
        window_blocks = self.window_count(main_blocks)
        per_main = (self.main_blocks - 1) // rows
        per_window = (self.window_blocks - 1) // rows
        return max(0, min((main_blocks - 1) // per_main, (window_blocks - 1) // per_window))


def split_cost(config, groups) -> SplitCost:
    rows = config.scheduler_config.max_num_seqs
    main = 1 + rows * sum(g.max_allocated_blocks_per_request(config) for g in groups[:-1])
    window = 1 + rows * groups[-1].max_allocated_blocks_per_request(config)
    return SplitCost(_bytes_per_block(groups[:-1]), groups[-1].page_size_bytes, main, window)


def _resize_window(config, window, main, page, window_span):
    """Maximize usable requests, then minimize block IDs and reserved bytes."""
    full_span = main[-1].block_size
    budget = getattr(config.cache_config, "kv_cache_memory_bytes", None)
    specs = window.kv_cache_specs
    unit = _kernel_unit(specs.values())
    if not unit or full_span % unit:
        return None
    limit = min(window.block_size, full_span)
    spans = range(unit, limit + 1, unit) if window_span is None else (window_span,)
    best = best_cost = None
    for span in spans:
        if not 0 < span <= limit or span % unit or full_span % span:
            continue
        resized = {n: replace(s, block_size=span, page_size_padded=None) for n, s in specs.items()}
        if any(
            not 0 < s.real_page_size_bytes <= page or s.real_page_size_bytes % s.get_block_stride_alignment()
            for s in resized.values()
        ):
            continue
        candidate = _as_group(SplitWindowGroup, window, span, resized)
        plan = split_cost(config, [*main, candidate])
        # Without an explicit budget the planner runs before memory profiling.
        rows = config.scheduler_config.max_num_seqs
        capacity = min(rows, plan.capacity(budget // plan.bytes_per_main_block, rows)) if budget else 0
        cost = (-capacity, plan.window_blocks, plan.bytes_per_main_block)
        if best_cost is None or cost < best_cost:
            best, best_cost = candidate, cost
    return best


def share_full_block_table(config, groups, layers, *, window_span=None):
    """Derive both pool layouts from the incoming specs or keep the native plan intact."""
    if not _supports_dflash_pools(config):
        return groups
    states, full, windows = [], [], []
    seen = set()
    for group in groups:
        specs = group.kv_cache_specs
        if not specs or group.host_resident or not specs.keys() <= layers.keys() or not seen.isdisjoint(specs):
            return groups
        seen.update(specs)
        if group.manager_cls is MambaManager and all(
            isinstance(s, MambaSpec) and not layers[n].is_draft for n, s in specs.items()
        ):
            states.append(group)
        elif group.manager_cls is DFlashSlidingWindowManager and all(
            isinstance(s, SlidingWindowSpec) and layers[n].is_draft and s.dtype == torch.bfloat16
            for n, s in specs.items()
        ):
            windows.append(group)
        elif group.manager_cls is FullAttentionManager and all(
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

    # Each state group can reuse the full width of the target pool. More
    # groups beyond this point consume extra block IDs without saving bytes.
    width = sum(not layers[n].is_draft for n in dense.layer_names)
    items = [(n, replace(s, page_size_padded=page)) for n, s in state.kv_cache_specs.items()]
    result = [replace(state, kv_cache_specs=dict(items[i : i + width])) for i in range(0, len(items), width)]
    result.append(merged)
    split = _resize_window(config, window, result, page, window_span)
    return [*result, split] if split is not None else groups
