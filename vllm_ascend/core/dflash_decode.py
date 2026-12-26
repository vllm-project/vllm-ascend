# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact mixed DFlash pages on decode-only consumers."""

from dataclasses import replace

import torch
from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, KVCacheGroupRole, KVCacheLayerConfig, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention.attention_c8_mxfp import AscendC8MXFPAttentionBackend
from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.utils import is_dcp_enabled, is_pcp_enabled


def _kernel_block_size(group: KVCacheGroup, spec: AttentionSpec, is_draft: bool) -> int | None:
    """Resolve the native kernel geometry only for supported attention layers."""
    if spec.tokens_per_state != 1:
        return None
    if is_draft:
        if spec.dtype == torch.bfloat16 and group.manager_cls in (FullAttentionManager, DFlashSlidingWindowManager):
            return AscendAttentionBackend.get_supported_kernel_block_sizes()[0]
    elif spec.dtype == torch.float8_e4m3fn and group.manager_cls is FullAttentionManager:
        return AscendC8MXFPAttentionBackend.get_supported_kernel_block_sizes()[0]
    return None


def _request_bytes(config: VllmConfig, groups: list[KVCacheGroup]) -> int:
    """Count resident bytes at the configured request limit, including page rounding.

    The managers account for sliding windows, in-flight tokens and speculative
    state. Splitting a group changes both the page cost and the number of pages.
    """
    return sum(group.max_allocated_blocks_per_request(config) * group.page_size_bytes for group in groups)


def compact_decode_groups(
    config: VllmConfig, layers: dict[str, KVCacheLayerConfig], groups: list[KVCacheGroup]
) -> list[KVCacheGroup]:
    """Give each layer a block table while keeping a common physical page pitch.

    All attention layers use the same number of native kernel blocks per
    page. Choose the smallest count that also holds the largest recurrent
    state. Splitting a wide group avoids reserving its whole width for a
    short draft window or a single state layer.
    """
    if (
        not groups
        or not getattr(getattr(config, "model_config", None), "max_model_len", None)
        or config.cache_config.get_resolved_kv_cache_layout() != KVCacheLayout.LBHNC
        or is_dcp_enabled(config)
        or is_pcp_enabled(config)
        or any(
            g.host_resident
            or g.role != KVCacheGroupRole.DEFAULT
            or getattr(g, "unprojected_specs", ())
            or not g.kv_cache_specs
            for g in groups
        )
    ):
        return groups

    kernel_blocks: dict[str, int] = {}
    state_bytes = 0
    packet_bytes = 0
    for group in groups:
        for name, spec in group.kv_cache_specs.items():
            if isinstance(spec, MambaSpec):
                if group.manager_cls is not MambaManager:
                    return groups
                state_bytes = max(state_bytes, spec.real_page_size_bytes)
                continue
            if not isinstance(spec, AttentionSpec):
                return groups
            block = _kernel_block_size(group, spec, layers[name].is_draft)
            if block is None:
                return groups
            kernel_blocks[name] = block
            packet = replace(spec, block_size=block, page_size_padded=None)
            packet_bytes = max(packet_bytes, packet.real_page_size_bytes)

    if not state_bytes or not packet_bytes or len(set(kernel_blocks.values())) != 2:
        return groups
    packets = cdiv(state_bytes, packet_bytes)
    page = packets * packet_bytes
    if page % 4096 or page >= max(g.page_size_bytes for g in groups):
        return groups

    result = []
    for group in groups:
        for name, spec in group.kv_cache_specs.items():
            span = kernel_blocks[name] * packets if name in kernel_blocks else group.block_size
            # Older Mamba specs additionally require page-level state alignment.
            if isinstance(spec, MambaSpec) and page % getattr(spec, "state_alignment", 1):
                return groups
            layout = replace(spec, block_size=span, page_size_padded=page)
            if page % layout.get_block_stride_alignment():
                return groups
            result.append(replace(group, block_size=span, kv_cache_specs={name: layout}))
    # A smaller individual page can still require more resident blocks.
    if _request_bytes(config, result) >= _request_bytes(config, groups):
        return groups
    return result
