# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""LBHNC slot planning for Qwen3.5 hybrid attention with a BF16 DFlash draft."""

from dataclasses import fields, replace
from math import gcd

import torch
from vllm.config import VllmConfig
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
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
                # Preserve the planned window block size, which core can rescale.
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
    narrow = _target_page_bytes(layers, groups)
    if not narrow or narrow >= pages.pop():
        return groups

    result: list[KVCacheGroup] = []
    for group in groups:
        # Drafts already have wide pages. Fill the remaining wide slots in
        # layer order without changing the order of the manager's block table.
        remaining = wide_slots - len(drafts.intersection(group.layer_names))
        logical = group.kv_cache_specs.copy()
        padded: dict[str, KVCacheSpec] = {}
        for name, spec in group.kv_cache_specs.items():
            if name not in drafts:
                logical[name] = replace(spec, page_size_padded=narrow)
                if remaining:
                    padded[name] = spec
                    remaining -= 1
            if not _is_aligned(padded.get(name, logical[name])):
                return groups
        result.append(
            SlotPaddedKVCacheGroup(
                **{f.name: getattr(group, f.name) for f in fields(KVCacheGroup) if f.name != "kv_cache_specs"},
                kv_cache_specs=logical,
                padded_specs=padded,
            )
        )
    return result
