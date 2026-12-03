# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Physical page layout shared by the QFA writer, reader and KV transfer."""

from dataclasses import replace
from math import prod
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec

QFA_INT8_NZ_DIM_FRAG = 32


def qfa_int8_packet_section_sizes(num_kv_heads: int, block_size: int, head_dim: int) -> tuple[int, int, int]:
    """Element counts per paged packet in physical order: K, K_descale, V.

    K/V payloads live in the operator's PA_NZ 5-D shape
    ``(Bn, N, D//32, Bs, 32)`` (INT8, one byte per element); the K descale is
    an FP32 section of shape ``(Bn, N, Bs)``. All three sections are strided views over one raw
    allocation per layer.
    """
    if num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("QFA INT8 requires positive head count and head dimension.")
    if head_dim % QFA_INT8_NZ_DIM_FRAG:
        raise ValueError(f"QFA INT8 packet requires head_dim divisible by {QFA_INT8_NZ_DIM_FRAG}, got {head_dim}.")
    if block_size <= 0:
        raise ValueError("QFA INT8 packet requires a positive block size.")
    kv_elems = num_kv_heads * block_size * head_dim
    kd_elems = num_kv_heads * block_size
    return kv_elems, kd_elems, kv_elems


def qfa_int8_page_size_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per paged packet: K + V INT8 payloads plus the FP32 K descale."""

    k_elems, kd_elems, v_elems = qfa_int8_packet_section_sizes(num_kv_heads, block_size, head_dim)
    # INT8 payload = 1 byte/elem; FP32 descale = 4 bytes/elem.
    return k_elems + v_elems + 4 * kd_elems


def qfa_int8_cache_spec(spec: "AttentionSpec") -> "AttentionSpec":
    """Budget the K descale into the page so the planner sizes the pool.

    Mirrors mxfp_cache_spec: keep the real D and the scheduler block size,
    raise ``state_content_bytes`` so the packet's extra FP32 section is
    accounted for in page_size_bytes.
    """
    if spec.head_size_v != spec.head_size or spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("QFA INT8 requires equal K/V dimensions and one state per token and KV head.")

    packet_bytes = qfa_int8_page_size_bytes(spec.num_kv_heads, spec.block_size, spec.head_size)
    content_bytes = packet_bytes // (spec.block_size * spec.num_kv_heads)
    # An earlier dtype-only alignment may have budgeted just K and V.
    padded = None if spec.page_size_padded is None else max(spec.page_size_padded, packet_bytes)
    return replace(spec, dtype=torch.int8, state_content_bytes=content_bytes, page_size_padded=padded)


def qfa_int8_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Three strided views over one raw INT8 allocation, PA_NZ contract.

    Returns ``(k_nz, k_descale, v_nz)``:
    - ``k_nz``/``v_nz``: ``(Bn, N, D//32, Bs, 32)`` INT8 (QFA layout_kv PA_NZ)
    - ``k_descale``: ``(Bn, N, Bs)`` FP32
    """
    if raw_tensor.ndim != 1 or raw_tensor.dtype != torch.int8 or raw_tensor.stride(0) != 1:
        raise ValueError("QFA INT8 raw cache must be a contiguous 1-D int8 view.")
    if num_kernel_blocks <= 0:
        raise ValueError("QFA INT8 cache requires at least one kernel block.")

    k_elems, kd_elems, v_elems = qfa_int8_packet_section_sizes(num_kv_heads, block_size, head_dim)
    payload_bytes = k_elems + 4 * kd_elems + v_elems
    pitch = payload_bytes if page_stride_bytes is None else page_stride_bytes
    if pitch < payload_bytes or raw_tensor.numel() < (num_kernel_blocks - 1) * pitch + payload_bytes:
        raise ValueError("QFA INT8 raw cache or physical page pitch is smaller than the packet.")
    # FP32 section alignment: k_elems is a multiple of head_dim (>=32), and the
    # pitch is a sum of 4-byte-multiple sections, so both divide by 4 exactly.
    if k_elems % 4 or pitch % 4:
        raise ValueError("QFA INT8 packet sections must be 4-byte aligned for the FP32 descale view.")
    # The raw cache can be a narrow view into a bigger group-packed storage
    # (vLLM #51718 packs all group layers into one tensor), so the base offset
    # may be nonzero; the FP32 descale view needs it 4-byte aligned.
    base_offset = raw_tensor.storage_offset()
    if base_offset % 4:
        raise ValueError("QFA INT8 raw cache base offset must be 4-byte aligned for the FP32 descale view.")

    def _strided_view(shape, offset_bytes, elem_dtype, elem_size):
        # Per-axis strides in elements: dims 1.. contiguous, dim0 = packet pitch.
        strides = (pitch // elem_size, *(prod(shape[i + 1 :]) for i in range(1, len(shape))))
        # ``storage_offset()`` counts 1-byte elements; the dtype views re-
        # express it in ``elem_dtype`` units, and ``as_strided`` takes an
        # absolute offset -- so convert base + section together. Adding the
        # base in byte units to the section in elem units (the previous form)
        # silently worked for offset-zero raw caches (CPU tests) and exploded
        # on the TP-aligned group-packed ones (A3 bring-up).
        storage_offset = (base_offset + offset_bytes) // elem_size
        return torch.as_strided(
            raw_tensor[: raw_tensor.numel() // elem_size * elem_size].view(elem_dtype),
            shape,
            strides,
            storage_offset=storage_offset,
        )

    nz_shape = (
        num_kernel_blocks,
        num_kv_heads,
        head_dim // QFA_INT8_NZ_DIM_FRAG,
        block_size,
        QFA_INT8_NZ_DIM_FRAG,
    )
    kd_shape = (num_kernel_blocks, num_kv_heads, block_size)
    return (
        _strided_view(nz_shape, 0, torch.int8, 1),  # K payload
        _strided_view(kd_shape, k_elems, torch.float32, 4),  # K descale
        _strided_view(nz_shape, k_elems + 4 * kd_elems, torch.int8, 1),  # V payload
    )


def qfa_cache_views_for_spec(
    raw: torch.Tensor, spec: "AttentionSpec", kernel_block_size: int, num_blocks: int, block_stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bind one PA_NZ packet per scheduler block in both P and D.

    The gap to the next scheduler block can contain other layers. A 1-D
    kernel-page stride cannot skip that gap only at scheduler boundaries.
    The native paged operator accepts the actual block size (A2/A3
    ValidateA8C8); grouping a scheduler block as one packet describes both
    split and unsplit block tables without touching another layer's bytes.
    """
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("QFA scheduler blocks must contain whole kernel pages.")
    payload = qfa_int8_page_size_bytes(spec.num_kv_heads, spec.block_size, spec.head_size)
    if spec.page_size_bytes < payload or block_stride < spec.page_size_bytes:
        raise ValueError("QFA scheduler page or physical stride is smaller than its packet.")
    return qfa_int8_paged_cache_views(
        raw, num_blocks, spec.num_kv_heads, spec.head_size, spec.block_size, page_stride_bytes=block_stride
    )


def qfa_physical_block_table(
    block_table: torch.Tensor, table_block_size: int, physical_block_size: int
) -> torch.Tensor:
    """Collapse the runner's expanded kernel pages to physical PA_NZ packet IDs."""
    if table_block_size <= 0 or physical_block_size % table_block_size:
        raise ValueError("QFA physical block size must be a multiple of the runner's block-table grain.")
    ratio = physical_block_size // table_block_size
    if ratio == 1:
        return block_table.to(torch.int32).contiguous()
    # The runner expands physical ID b into [b*ratio, ..., b*ratio+ratio-1].
    # Only token positions within seqused_kv are read by the operator.
    return torch.div(block_table[:, ::ratio], ratio, rounding_mode="floor").to(torch.int32).contiguous()


def is_qfa_cache_spec(spec: "AttentionSpec") -> bool:
    return spec.dtype == torch.int8 and spec.state_content_bytes == 2 * spec.head_size + 4
