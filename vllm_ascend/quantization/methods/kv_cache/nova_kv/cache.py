# SPDX-License-Identifier: Apache-2.0
"""NOVA-KV packet geometry and zero-copy views of padded pages."""

import torch

from vllm_ascend.quantization.methods.kv_cache.nova_kv.codec import GROUP_SIZE


def packet_bytes(head_dim: int) -> int:
    if head_dim < GROUP_SIZE or head_dim % GROUP_SIZE:
        raise ValueError("NOVA-KV head dimension must be divisible by four")
    return head_dim // 2 + 6


def cache_views(raw: torch.Tensor, spec, kernel_block_size: int):
    if isinstance(raw, (tuple, list)):
        raise ValueError("NOVA-KV requires a combined raw cache allocation")
    if raw.dtype not in (torch.int8, torch.uint8) or raw.ndim != 1 or not raw.is_contiguous():
        raise ValueError("NOVA-KV requires a contiguous one-dimensional byte allocation")
    if raw.numel() % spec.page_size_bytes or spec.page_size_bytes % 2 or raw.storage_offset() % 2:
        raise ValueError("NOVA-KV cache pages must be complete and BF16 aligned")
    if spec.block_size * spec.num_kv_heads * packet_bytes(spec.head_size) > spec.page_size_bytes:
        raise ValueError("NOVA-KV page is smaller than its packed contents")
    pages = raw.numel() // spec.page_size_bytes
    shape = (pages, spec.block_size, spec.num_kv_heads, packet_bytes(spec.head_size))
    if spec.block_size != kernel_block_size:
        raise ValueError("NOVA-KV reference backend does not split kernel pages")
    return torch.as_strided(
        raw.view(torch.uint8),
        shape,
        (spec.page_size_bytes, spec.num_kv_heads * shape[-1], shape[-1], 1),
    )


def planar_cache_views(cache):
    """Reinterpret allocator-owned pages, preserving padding between pages."""
    if cache.dtype != torch.uint8 or cache.ndim != 4 or cache.stride(-1) != 1:
        raise ValueError("NOVA-KV requires a four-dimensional packed byte cache")
    pages, page, heads, packet = cache.shape
    payload = (packet - 6) // 2
    if packet != 2 * payload + 6 or payload != 64 or page % 32:
        raise ValueError("compressed kernel requires dim=256 and page divisible by 32")
    stride = cache.stride(0)
    content = page * heads * packet
    if stride < content or stride % 2 or cache.storage_offset() % 2:
        raise ValueError("cache page stride must fit content and BF16 alignment")
    code_bytes = heads * payload * page
    shape = (pages, heads, payload, page)
    strides = (stride, payload * page, page, 1)
    base = cache.storage_offset()
    key = torch.as_strided(cache, shape, strides, base)
    value = torch.as_strided(cache, shape, strides, base + code_bytes)
    scale_bytes = torch.as_strided(cache, (pages, heads * 6 * page), (stride, 1), base + 2 * code_bytes)
    scales = scale_bytes.view(torch.bfloat16).view(pages, heads, 3, page)
    return key, value, scales
