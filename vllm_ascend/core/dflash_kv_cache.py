# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan mixed target and draft cache groups for DFlash."""

from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig


def plan_dflash_groups(
    config: VllmConfig, groups: list[KVCacheGroup], layers: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup]:
    """Keep dense draft kernels separate and reuse padding on eligible producers."""
    if getattr(config.cache_config, "cache_dtype", None) != "mxfp8":
        return groups
    groups = _split_mixed_groups(groups, layers)
    if not _can_align_windows(config) or any(getattr(g, "unprojected_specs", None) for g in groups):
        return groups

    # The draft may be replicated while target pages are interleaved across
    # context ranks. Only compare complete, non-partitioned page layouts.
    from vllm_ascend.attention.utils import is_dcp_enabled, is_pcp_enabled

    if is_dcp_enabled(config) or is_pcp_enabled(config):
        return groups
    return _align_windows(groups, layers)


def _split_mixed_groups(groups: list[KVCacheGroup], layers: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    """Separate dense drafts when the target and draft require different kernel blocks."""
    result = []
    for group in groups:
        if not issubclass(group.manager_cls, FullAttentionManager):
            result.append(group)
            continue

        # A shared manager block (e.g. 1024) can be divisible by both kernel
        # blocks (512 and 128) even though no single kernel block works for both.
        specs = group.kv_cache_specs
        draft = {
            name: spec for name, spec in specs.items() if layers[name].is_draft and spec.dtype != torch.float8_e4m3fn
        }
        if draft and any(not layers[n].is_draft and s.dtype == torch.float8_e4m3fn for n, s in specs.items()):
            target = {name: spec for name, spec in specs.items() if name not in draft}
            result.extend(replace(group, kv_cache_specs=bucket) for bucket in (target, draft))
        else:
            result.append(group)
    return result


def _can_align_windows(config: VllmConfig) -> bool:
    transfer = config.kv_transfer_config
    return (
        transfer is not None
        and transfer.kv_connector == "MooncakeConnectorV2"
        and transfer.is_kv_producer
        and not transfer.is_kv_consumer
        and config.model_config.is_hybrid
        and getattr(config.speculative_config, "prefill_context_kv_only", False)
        and config.cache_config.prefix_match_unit is None
        and config.cache_config.enable_prefix_caching
    )


def _align_windows(groups: list[KVCacheGroup], layers: dict[str, KVCacheLayerConfig]) -> list[KVCacheGroup]:
    """Use existing draft page padding to match the target prefix boundary."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    # cache_config.block_size may still be unresolved on the scheduler.
    # Use the planned full-attention span on both the scheduler and workers.
    target_blocks = {
        group.block_size
        for group in groups
        if issubclass(group.manager_cls, FullAttentionManager)
        and any(not layers[name].is_draft for name in group.layer_names)
    }
    if len(target_blocks) != 1:
        return groups

    span = target_blocks.pop()
    aligned = list(groups)
    for i, group in enumerate(groups):
        if group.manager_cls is not DFlashSlidingWindowManager or group.block_size >= span:
            continue
        if span % group.block_size or not all(layers[name].is_draft for name in group.layer_names):
            continue
        # Only change the manager span. The backend still selects its native
        # kernel block, and every layer must fit in its original allocation.
        layouts = {}
        for name, spec in group.kv_cache_specs.items():
            wider = replace(spec, block_size=span, page_size_padded=None)
            if wider.real_page_size_bytes > spec.page_size_bytes:
                break
            layouts[name] = replace(wider, page_size_padded=spec.page_size_bytes)
        else:
            aligned[i] = replace(group, block_size=span, kv_cache_specs=layouts)
    return aligned
