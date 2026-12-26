# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""LBHNC slot planning for Qwen3.5 hybrid attention with a BF16 DFlash draft."""

from dataclasses import fields, replace
from math import gcd, lcm

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheLayerConfig, KVCacheSpec, KVQuantMode, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_interface import SlotPaddedKVCacheGroup
from vllm_ascend.utils import is_qfa_int8_kv_quant


def _supports_slot_padding(config: VllmConfig) -> bool:
    """Only the native LBHNC planner and per-layer stride-aware transfer can share slots."""
    if config.cache_config.get_resolved_kv_cache_layout() is not KVCacheLayout.LBHNC:
        return False
    if config.model_config.supports_kv_cache_grouping or config.scheduler_config.disable_hybrid_kv_cache_manager:
        return False

    # The slot order must be local to one stage with no context sharding or KVPP remapping.
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size,
        parallel.prefill_context_parallel_size,
        parallel.decode_context_parallel_size,
    ) != (1, 1, 1):
        return False
    if KVPPConfig.from_vllm_config(config).size != 1:
        return False

    transfer = config.kv_transfer_config
    if transfer is None:
        return True
    # An external module takes precedence over the registered connector name.
    return (
        transfer.kv_connector == "MooncakeConnectorV2"
        and transfer.kv_connector_module_path is None
        and not transfer.get_from_extra_config("use_layerwise", False)
    )


def _target_page_bytes(layers: dict[str, KVCacheLayerConfig], groups: list[KVCacheGroup]) -> int | None:
    """Recover the largest original target page only if core just padded those layers."""
    page = 0
    for group in groups:
        for name, spec in group.kv_cache_specs.items():
            layer = layers[name]
            if layer.is_draft:
                if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
                    return None
                if spec.dtype != torch.bfloat16 or not spec.dcp_sharded:
                    return None
                continue
            if not isinstance(spec, MambaSpec):
                if not isinstance(spec, FullAttentionSpec) or spec.dtype != torch.int8:
                    return None
                if spec.kv_quant_mode != KVQuantMode.CUSTOM or spec.state_content_bytes is None:
                    return None
            if replace(layer.spec, page_size_padded=spec.page_size_padded) != spec:
                return None
            page = max(page, layer.spec.page_size_bytes)
    return page


def _is_aligned(spec: KVCacheSpec) -> bool:
    # Every QFA kernel page must start on an FP32 descale boundary.
    alignment = spec.block_stride_alignment
    if isinstance(alignment, MultipleOf):
        ratio = spec.block_size // gcd(spec.block_size, alignment.base)
        if spec.page_size_bytes % (ratio * torch.float32.itemsize):
            return False
    return spec.page_size_bytes % spec.get_block_stride_alignment() == 0


def _compact_window_groups(
    config: VllmConfig, groups: list[KVCacheGroup], drafts: set[str], page_bytes: int
) -> list[KVCacheGroup] | None:
    """Fit an independent draft window into a target slot without splitting a kernel page."""
    cache = config.cache_config
    if not cache.use_replayssm or not cache.enable_prefix_caching:
        return None
    transfer = config.kv_transfer_config
    if transfer is not None:
        # Both peers must derive the same block-to-kernel-page mapping.
        for role in ("prefill", "decode"):
            peer = transfer.get_from_extra_config(role, {})
            if not isinstance(peer, dict) or peer.get("tp_size") != config.parallel_config.tensor_parallel_size:
                return None

    windows = [g for g in groups if issubclass(g.manager_cls, DFlashSlidingWindowManager)]
    if len(windows) != 1:
        return None
    window = windows[0]
    if not window.prefix_cacheable or not drafts.issuperset(window.layer_names) or len(window.distinct_specs) != 1:
        return None
    spec = window.distinct_specs[0]
    if not isinstance(spec, SlidingWindowSpec) or not isinstance(spec.block_stride_alignment, MultipleOf):
        return None

    span, remainder = divmod(page_bytes * spec.block_size, spec.real_page_size_bytes)
    if remainder or not 0 < span < window.block_size or window.block_size % span:
        return None
    if span % spec.block_stride_alignment.base or span % (cache.prefix_match_unit or 1):
        return None

    # Full-attention drafts keep their original pages beyond the shared target slots.
    target_width = max(len(g.kv_cache_specs.keys() - drafts) for g in groups)
    if len(window.layer_names) >= target_width:
        return None
    for group in groups:
        if group.block_size != window.block_size:
            return None
        if group is not window and not drafts.isdisjoint(group.layer_names[:target_width]):
            return None

    resized = replace(spec, block_size=span, page_size_padded=None)
    if resized.page_size_bytes != page_bytes or not _is_aligned(resized):
        return None
    compact = _min_target_page_bytes(groups, drafts)
    if compact >= page_bytes:
        return None
    # Keep the original groups intact so any unsupported stride can fall back.
    resized_window = replace(window, block_size=span, kv_cache_specs=dict.fromkeys(window.layer_names, resized))
    resized_groups = [resized_window if g is window else g for g in groups]
    return _pad_slots(resized_groups, drafts, narrow=compact, wide=page_bytes, wide_slots=len(window.layer_names))


def _min_target_page_bytes(groups: list[KVCacheGroup], drafts: set[str]) -> int:
    """Align the largest actual QFA packet or GDN state tuple, including replay."""
    specs = {s for g in groups for name, s in g.kv_cache_specs.items() if name not in drafts}
    alignment = lcm(
        *(s.state_alignment if isinstance(s, MambaSpec) else s.block_size * torch.float32.itemsize for s in specs)
    )
    return round_up(max(s.real_page_size_bytes for s in specs), alignment)


def _pad_slots(
    groups: list[KVCacheGroup], drafts: set[str], *, narrow: int, wide: int, wide_slots: int
) -> list[KVCacheGroup] | None:
    """Pad only the physical target slots shared with draft pages of the given width."""
    result: list[KVCacheGroup] = []
    for group in groups:
        logical = group.kv_cache_specs.copy()
        padded: dict[str, KVCacheSpec] = {}
        # A full draft can be wider than the window and then owns a separate slot.
        occupied = sum(logical[name].page_size_bytes == wide for name in drafts.intersection(logical))
        remaining = wide_slots - occupied
        for name, spec in logical.items():
            if name not in drafts:
                if isinstance(spec, MambaSpec) and (narrow % spec.state_alignment or wide % spec.state_alignment):
                    return None
                logical[name] = replace(spec, page_size_padded=narrow)
                if remaining > 0:
                    padded[name] = replace(spec, page_size_padded=wide)
                    remaining -= 1
            if not _is_aligned(padded.get(name, logical[name])):
                return None
        result.append(
            SlotPaddedKVCacheGroup(
                **{f.name: getattr(group, f.name) for f in fields(KVCacheGroup) if f.name != "kv_cache_specs"},
                kv_cache_specs=logical,
                padded_specs=padded,
            )
        )
    return result


def compact_dflash_pages(
    config: VllmConfig, layers: dict[str, KVCacheLayerConfig], groups: list[KVCacheGroup]
) -> list[KVCacheGroup]:
    """Overlay the widest draft group first, keeping one metadata spec per target layout."""
    speculative = getattr(config, "speculative_config", None)
    if speculative is None or speculative.method != "dflash" or not is_qfa_int8_kv_quant(config):
        return groups
    if config.model_config.hf_text_config.model_type not in ("qwen3_5_text", "qwen3_5_moe_text"):
        return groups
    if not _supports_slot_padding(config) or not any(issubclass(g.manager_cls, MambaManager) for g in groups):
        return groups

    drafts = {name for name, layer in layers.items() if layer.is_draft}
    wide_slots = max(len(drafts.intersection(g.layer_names)) for g in groups)
    if not wide_slots or wide_slots == max(len(g.layer_names) for g in groups):
        return groups
    pages = {spec.page_size_bytes for g in groups for spec in g.kv_cache_specs.values()}
    if len(pages) != 1:
        return groups
    wide = pages.pop()
    narrow = _target_page_bytes(layers, groups)
    if not narrow or narrow >= wide:
        return groups

    compact = _compact_window_groups(config, groups, drafts, narrow)
    if compact is not None:
        return compact
    return _pad_slots(groups, drafts, narrow=narrow, wide=wide, wide_slots=wide_slots) or groups
