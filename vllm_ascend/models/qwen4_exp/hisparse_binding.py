# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HiSparse planning for Qwen BF16 draft pages alongside quantized targets."""

import math
from dataclasses import replace
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

# Pack up to 768 tokens of single-head D256 BF16 draft KV per shared
# C8/GDN slot. Other head layouts use one kernel page per manager block.
QSA_DRAFT_PAGES_PER_BLOCK = 6


def plan_qsa_draft_pages(vllm_config: VllmConfig, layer: Any, spec: KVCacheSpec) -> KVCacheSpec:
    """Keep BF16 draft manager blocks divisible into contiguous GBSA pages."""
    if not getattr(layer.get_attn_backend(), "uses_qsa_page_major_kv_view", False):
        return spec
    from .c8_formats import QSAInt8C8Spec, QSAMXSpec

    if isinstance(spec, (QSAMXSpec, QSAInt8C8Spec)):
        # Core gives each dense draft a single tensor. Quantized QSA also
        # needs separate scale planes, which cannot be bound to that tensor.
        raise ValueError(
            "HiSparse QSA draft KV needs dense pages. Use --kv-cache-dtype-skip-layers "
            "with the global layer indices of the MTP draft."
        )
    if spec.dtype != torch.bfloat16:
        return spec
    from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE, MXFP8_HEAD_DIM

    from .cache_config import qsa_resident_max_len

    pages = 1
    if spec.num_kv_heads == 1 and spec.head_size == MXFP8_HEAD_DIM and qsa_resident_max_len(vllm_config) is not None:
        pages = QSA_DRAFT_PAGES_PER_BLOCK
    kernel_spec = replace(spec, block_size=GBSA_PAGE_SIZE, page_size_padded=None)
    token_bytes = spec.num_kv_heads * spec.head_size * get_dtype_size(spec.dtype)
    return replace(
        kernel_spec,
        block_size=GBSA_PAGE_SIZE * pages,
        block_stride_alignment=pages * math.lcm(kernel_spec.get_block_stride_alignment(), token_bytes),
    )


def prepare_qsa_draft_cache(layer: Any, cache: Any) -> Any:
    """Expose the padded BF16 draft slot as individual GBSA pages before Core binds it."""
    from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_PAGE_SIZE

    if not isinstance(cache, torch.Tensor) or cache.ndim != 4 or cache.shape[-2] <= GBSA_PAGE_SIZE:
        return cache
    # The slot table expands each manager block into consecutive kernel
    # pages. Spread the slot padding evenly to preserve the same mapping.
    pages, tail = divmod(cache.shape[-2], GBSA_PAGE_SIZE)
    if tail:
        raise ValueError("HiSparse QSA draft blocks must contain whole kernel pages")
    blocks, heads, _, width = cache.shape
    page_stride, rem = divmod(cache.stride(0), pages)
    if (
        rem
        or heads != 2
        or cache.dtype != torch.bfloat16
        or width != layer.num_kv_heads * layer.head_dim
        or cache.stride(-1) != 1
        or page_stride < heads * GBSA_PAGE_SIZE * width
        or page_stride % width
    ):
        raise ValueError("HiSparse QSA draft needs evenly spaced, row-aligned K/V pages")
    return cache.as_strided(
        (blocks * pages, heads, GBSA_PAGE_SIZE, width),
        (page_stride, GBSA_PAGE_SIZE * width, width, 1),
    )


def plan_qsa_hisparse_specs(vllm_config, specs, layers):
    """Apply draft page geometry after the common attention layout bridge."""
    planned = {
        name: plan_qsa_draft_pages(vllm_config, layers[name], spec)
        if getattr(layers.get(name), "is_draft_layer", False)
        else spec
        for name, spec in specs.items()
    }
    return _align_qsa_scheduler_blocks(vllm_config, planned)


def _align_qsa_scheduler_blocks(vllm_config, specs):
    """Use one planning size before Core selects 128-token QSA kernel pages."""
    cache = getattr(vllm_config, "cache_config", None)
    if not getattr(cache, "enable_prefix_caching", False):
        return specs
    sizes = {
        spec.block_size for spec in specs.values() if isinstance(spec, AttentionSpec) and spec.cache_role is not None
    }
    if len(sizes) < 2:
        return specs
    from .cache_config import qsa_resident_max_len

    if qsa_resident_max_len(vllm_config) is None:
        return specs
    # GDN can enlarge the target scheduler block after the draft indexer
    # captured its cache config. The regular BF16 draft, raw ring and GDN
    # have their own managers and must keep their original layouts.
    return {
        name: spec.copy_with_new_block_size(cache.block_size)
        if isinstance(spec, AttentionSpec) and spec.cache_role is not None and spec.block_size != cache.block_size
        else spec
        for name, spec in specs.items()
    }
