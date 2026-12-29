# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A 9 MiB BF16 draft page can pad every ~2.28 MiB QFA/GDN page to 9 MiB (TP2).

Keep LBHNC so Mooncake can shard heads across unequal TP ranks when a logical
block spans multiple 128-token kernel pages. BLHNC cannot yet transfer these
split pages. The full draft keeps the target block table but occupies its own
region. A smaller draft window can reuse target slots at distinct block IDs
from the same BlockPool, without widening any target layers.

TODO: retire this workaround when upstream separates the draft pool or Ascend
supports large kernel blocks with BLHNC and disaggregated serving.
"""

from collections import defaultdict
from dataclasses import replace
from math import gcd, lcm

import torch
from vllm.config import VllmConfig
from vllm.logger import logger
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig, get_dspark_swa_block_size, use_dspark_independent_block_pool
from vllm_ascend.core.dspark_block_pool import DSparkWindowManager
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.utils import is_qfa_int8_kv_quant


def _supports_hybrid_layout(config: VllmConfig, method: str) -> bool:
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != method or not is_qfa_int8_kv_quant(config):
        return False
    layout = config.cache_config.get_resolved_kv_cache_layout()
    if layout is not KVCacheLayout.LBHNC and not (
        layout is KVCacheLayout.LBNHC and method == "dspark" and use_dspark_independent_block_pool(config)
    ):
        return False
    if config.model_config.supports_kv_cache_grouping or config.scheduler_config.disable_hybrid_kv_cache_manager:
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
        and transfer.kv_connector_module_path is None
        and not transfer.get_from_extra_config("use_layerwise", False)
    )


def _target_specs(config: VllmConfig, groups: list[KVCacheGroup], *, method: str = "dflash") -> set[KVCacheSpec] | None:
    """Recognize the same QFA/state and draft layout before and after compaction."""
    if not _supports_hybrid_layout(config, method):
        return None
    states: set[KVCacheSpec] = set()
    attention: set[KVCacheSpec] = set()
    has_draft = False
    for spec in (s for g in groups for s in g.kv_cache_specs.values()):
        if isinstance(spec, MambaSpec):
            states.add(spec)
        elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)) and spec.is_draft:
            if not spec.dcp_sharded or spec.dtype != torch.bfloat16:
                return None
            has_draft = True
        elif isinstance(spec, FullAttentionSpec) and spec.dtype == torch.int8 and spec.state_content_bytes is not None:
            attention.add(spec)
        else:
            return None
    targets = states | attention
    if not (states and attention and has_draft) or len({s.page_size_bytes for s in targets}) != 1:
        return None
    return targets


def resize_dspark_window(config: VllmConfig, groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    """Choose shared-page packing or one independently allocated draft window."""
    span = get_dspark_swa_block_size(config)
    private = use_dspark_independent_block_pool(config)
    if span is None and not private:
        return groups
    result = _try_dspark_window(config, groups, span, private)
    if result is None:
        logger.warning_once(
            "Incompatible DSpark KV layout for dspark_swa_block_size=%s, dspark_independent_block_pool=%s. "
            "Keeping native blocks.",
            span,
            private,
        )
        return groups
    return result


def _supports_dspark_private_pool(config: VllmConfig) -> bool:
    # Cache events identify blocks without a pool, so overlapping IDs are ambiguous.
    if getattr(getattr(config, "kv_events_config", None), "enable_kv_cache_events", False):
        return False
    transfer = config.kv_transfer_config
    if transfer is None:
        return True

    # Mooncake pull keeps group-local IDs and uses each layer's base and stride.
    # _supports_hybrid_layout already excludes external and layerwise connectors.
    # TODO: Extend beyond whole-page TP1 transfers after validating sharded pages.
    if (
        transfer.kv_connector not in ("MooncakeConnectorV2", "MooncakePullConnector")
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
        or config.parallel_config.tensor_parallel_size != 1
        or config.cache_config.get_resolved_kv_cache_layout() is not KVCacheLayout.LBHNC
    ):
        return False
    for side in ("prefill", "decode"):
        peer = transfer.get_from_extra_config(side, None)
        if not isinstance(peer, dict) or peer.get("tp_size") != 1 or peer.get("pp_size", 1) != 1:
            return False
    return True


def _try_dspark_window(
    config: VllmConfig, groups: list[KVCacheGroup], span: int | None, private: bool
) -> list[KVCacheGroup] | None:
    targets = _target_specs(config, groups, method="dspark")
    if not targets or config.model_config.hf_config.model_type not in ("qwen3_5_moe", "qwen3_5_moe_text"):
        return None
    if private and not _supports_dspark_private_pool(config):
        return None
    page = next(iter(targets)).page_size_bytes
    drafts = [g for g in groups if any(getattr(s, "is_draft", False) for s in g.kv_cache_specs.values())]
    if len(drafts) != 1 or not issubclass(drafts[0].manager_cls, DFlashSlidingWindowManager):
        return None
    window = drafts[0]
    if span is None:
        span = window.block_size
    # Use the full-attention span. A GDN state may span the whole model length.
    full = {s.block_size for s in targets if isinstance(s, FullAttentionSpec)}
    if len(full) != 1 or full.pop() % span or config.cache_config.prefix_match_unit not in (None, span):
        return None
    if span < window.block_size or span % window.block_size:
        return None

    layers: dict[str, KVCacheSpec] = {}
    for name, spec in window.kv_cache_specs.items():
        if (
            not isinstance(spec, SlidingWindowSpec)
            or not spec.is_draft
            or spec.block_size != window.block_size
            or spec.page_size_bytes != page
            or span > spec.sliding_window
            or not isinstance(spec.block_stride_alignment, MultipleOf)
        ):
            return None
        kernel = spec.block_stride_alignment.base
        if span % kernel:
            return None
        resized = replace(spec, block_size=span, page_size_padded=None)
        if private:
            # The draft no longer aliases QFA/GDN. Pay for its native BF16
            # payload, without the shared allocator's target-slot padding.
            if resized.page_size_bytes % resized.get_block_stride_alignment():
                return None
            layers[name] = resized
            continue
        # Each kernel page must have an integral BF16 stride. Keep all padding
        # within the original layer slot so the global block budget is unchanged.
        if resized.real_page_size_bytes > page or page % ((span // kernel) * spec.dtype.itemsize):
            return None
        resized = replace(resized, page_size_padded=page)
        if page % resized.get_block_stride_alignment():
            return None
        layers[name] = resized

    updated = replace(window, kv_cache_specs=layers, block_size=span)
    if private:
        updated = replace(updated, manager_config=replace(window.manager_config, manager_cls=DSparkWindowManager))
    logger.info_once(
        "DSpark SWA manager block %d -> %d tokens, %d bytes per layer.",
        window.block_size,
        span,
        next(iter(layers.values())).page_size_bytes,
    )
    return [updated if group is window else group for group in groups]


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


def compact_dflash_pages(config: VllmConfig, groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    targets = _target_specs(config, groups)
    if not targets:
        return groups
    pages = {s.page_size_bytes for group in groups for s in group.kv_cache_specs.values()}
    target_bytes = round_up(max(s.real_page_size_bytes for s in targets), lcm(*map(_target_alignment, targets)))
    if len(pages) != 1 or target_bytes >= pages.pop():
        return groups

    padded = {spec: replace(spec, page_size_padded=target_bytes) for spec in targets}
    prefix_unit = config.cache_config.prefix_match_unit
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
