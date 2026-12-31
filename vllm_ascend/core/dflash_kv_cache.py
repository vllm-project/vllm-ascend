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
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig, use_dspark_independent_block_pool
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


def _target_specs(
    config: VllmConfig, groups: list[KVCacheGroup], *, method: str = "dflash"
) -> list[KVCacheSpec] | None:
    """Recognize the same QFA/state and draft layout before and after compaction."""
    if not _supports_hybrid_layout(config, method):
        return None
    states: list[KVCacheSpec] = []
    attention: list[KVCacheSpec] = []
    has_draft = False
    for spec in (s for g in groups for s in g.kv_cache_specs.values()):
        if isinstance(spec, MambaSpec):
            states.append(spec)
        elif isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)) and spec.is_draft:
            if not spec.dcp_sharded or spec.dtype != torch.bfloat16:
                return None
            has_draft = True
        elif isinstance(spec, FullAttentionSpec) and spec.dtype == torch.int8 and spec.state_content_bytes is not None:
            attention.append(spec)
        else:
            return None
    targets = states + attention
    if not (states and attention and has_draft) or len({s.page_size_bytes for s in targets}) != 1:
        return None
    return targets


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


def _pack_window(
    group: KVCacheGroup, full_span: int, target_bytes: int, prefix_unit: int | None, *, private: bool
) -> KVCacheGroup | None:
    """Choose the largest legal manager span without changing the kernel or attention window."""
    specs = iter(group.kv_cache_specs.values())
    spec = next(specs, None)
    if (
        not isinstance(spec, SlidingWindowSpec)
        or not spec.is_draft
        or not isinstance(spec.block_stride_alignment, MultipleOf)
        or spec.block_size != group.block_size
        or any(other != spec or not other.is_draft for other in specs)
    ):
        return None

    kernel = spec.block_stride_alignment.base
    unit = lcm(kernel, prefix_unit or 1)
    # An explicit block-aligned hash must remain reachable even when it
    # requires a separate, larger DFlash page. Core validates partial hits.
    exact = prefix_unit is not None and prefix_unit >= kernel
    limit = min(full_span, spec.sliding_window)
    if exact:
        limit = min(limit, prefix_unit)
    elif private:
        # Private pages pay for every token. They have no target padding to reuse.
        limit = min(limit, group.block_size)
    else:
        limit = min(limit, target_bytes * spec.block_size // spec.unpadded_page_size_bytes)

    for span in range(limit // unit * unit, 0, -unit):
        if full_span % span:
            continue
        resized = replace(spec, block_size=span, page_size_padded=None)
        if not private:
            if (
                resized.real_page_size_bytes <= target_bytes
                and target_bytes % ((span // kernel) * spec.dtype.itemsize) == 0
            ):
                resized = replace(resized, page_size_padded=target_bytes)
            elif not exact:
                continue
        if resized.page_size_bytes % resized.get_block_stride_alignment():
            continue
        manager = replace(group.manager_config, manager_cls=DSparkWindowManager) if private else group.manager_config
        return replace(
            group, block_size=span, kv_cache_specs=dict.fromkeys(group.layer_names, resized), manager_config=manager
        )
    return None


def _bytes_per_block(groups: list[KVCacheGroup]) -> int:
    return sum(max(g.page_size_bytes for g in pool) for pool in _pools_by_page_size(groups))


def _prefer_unsplit(groups: list[KVCacheGroup], split: list[KVCacheGroup], index: int, max_len: int) -> bool:
    """Keep a larger page only if it saves memory at both the first full window and long context."""
    window = groups[index]
    params = window.manager_config.params
    old_size, new_size = _bytes_per_block(groups), _bytes_per_block(split)
    for length in (min(params.sliding_window, max_len), max_len):
        # Cold prefill holds one state per GDN group. Full attention grows
        # with the prompt. Only the retained tail of the draft has real IDs.
        end = length + params.num_lookahead_tokens
        start = max(0, length - params.tail_tokens)
        other = sum(
            1 if issubclass(g.manager_cls, MambaManager) else cdiv(end, g.block_size)
            for i, g in enumerate(groups)
            if i != index
        )
        before = other + cdiv(end, window.block_size) - start // window.block_size
        span = split[index].block_size
        after = other + cdiv(end, span) - start // span
        if before * old_size > after * new_size:
            return False
    return True


# TODO: Retire automatic expansion when upstream unify_kv_cache_spec_page_size
# handles non-divisible floor divisors with page_size_padded.
def compact_dflash_pages(config: VllmConfig, groups: list[KVCacheGroup]) -> list[KVCacheGroup]:
    """Pack DFlash and DSpark windows into the same QFA/GDN page geometry."""
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method not in ("dflash", "dspark"):
        return groups
    dspark = speculative.method == "dspark"
    targets = _target_specs(config, groups, method=speculative.method)
    if not targets:
        return groups
    private = dspark and use_dspark_independent_block_pool(config)
    if private and not _supports_dspark_private_pool(config):
        logger.warning_once("Independent DSpark pool is unsupported for this layout. Keeping native blocks.")
        return groups

    full = {s.block_size for s in targets if isinstance(s, FullAttentionSpec)}
    pages = {s.page_size_bytes for g in groups for s in g.kv_cache_specs.values()}
    windows = [g for g in groups if issubclass(g.manager_cls, DFlashSlidingWindowManager)]
    if len(full) != 1 or len(pages) != 1 or len(windows) != 1:
        return groups
    window = windows[0]
    if dspark and any(
        isinstance(s, (FullAttentionSpec, SlidingWindowSpec)) and s.is_draft
        for g in groups
        if g is not window
        for s in g.kv_cache_specs.values()
    ):
        return groups

    original_bytes = next(iter(pages))
    target_bytes = original_bytes
    if not dspark:
        target_bytes = round_up(max(s.real_page_size_bytes for s in targets), lcm(*map(_target_alignment, targets)))
        if target_bytes >= original_bytes:
            return groups

    prefix_unit = config.cache_config.prefix_match_unit
    packed = _pack_window(window, next(iter(full)), target_bytes, prefix_unit, private=private)
    if dspark:
        if packed is None or (
            not private and next(iter(packed.kv_cache_specs.values())).page_size_bytes != target_bytes
        ):
            return groups
        logger.info_once(
            "DSpark SWA manager block %d -> %d tokens, %d bytes per layer.",
            window.block_size,
            packed.block_size,
            next(iter(packed.kv_cache_specs.values())).page_size_bytes,
        )
        return [packed if g is window else g for g in groups]

    # The full draft shares the target table but needs a separate physical
    # region. Compare both feasible layouts at the same prompt length.
    unsplit = []
    for group in groups:
        layers = {
            name: replace(spec, page_size_padded=target_bytes)
            if isinstance(spec, MambaSpec) or not spec.is_draft
            else spec
            for name, spec in group.kv_cache_specs.items()
        }
        if any(s.page_size_bytes % s.get_block_stride_alignment() for s in layers.values()):
            return groups
        unsplit.append(replace(group, kv_cache_specs=layers))
    compact = unsplit
    if packed is not None:
        index = groups.index(window)
        split = unsplit.copy()
        split[index] = packed
        # Ascend's fine-grained DFlash manager can reuse partial prefixes
        # with either span as long as the requested hash divides the block.
        if (prefix_unit and window.block_size % prefix_unit) or not _prefer_unsplit(
            unsplit, split, index, config.model_config.max_model_len
        ):
            compact = split
    return compact if _bytes_per_block(compact) < max(g.page_size_bytes for g in groups) else groups
