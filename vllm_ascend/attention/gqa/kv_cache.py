# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

"""Physical QFA packet layouts shared by KV cache planning, allocation and attention."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from vllm_ascend.worker.utils import make_page_strided_cache_view

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import AttentionSpec

    from vllm_ascend.attention.utils import KVCacheRuntimeShapes


def _page_pitch(raw: torch.Tensor, blocks: int, payload: int, pitch: int | None, scheme: str) -> int:
    if raw.ndim != 1 or raw.dtype != torch.int8 or raw.stride(0) != 1:
        raise ValueError(f"{scheme} raw cache must be a contiguous 1-D int8 view.")
    if blocks <= 0:
        raise ValueError(f"{scheme} cache requires at least one kernel block.")
    if pitch is None:
        pitch = payload
    if pitch < payload or raw.numel() < blocks * pitch:
        raise ValueError(f"{scheme} raw cache or physical page pitch is smaller than the payload.")
    return pitch


# KV cache MXFP8 scale layouts, PA_NZ flavor (QFA layout_kv="PA_NZ"; golden
# reference: quant_flash_attn_golden.py "PA_NZ: fp8=[Bn,N,D//32,Bs,32],
# Kscale=[Bn,N,Bs//16,D//64,16,2], Vscale=[Bn,N,D//16,Bs//64,16,2]").
# Both allocators expose views in packet order [K | K_scale | V | V_scale | padding].
# All four views share the physical block pitch.
# The trailing 2 stores even/odd 32-element MX scale groups.
# K scale token:  [num_tokens, num_kv_heads, head_dim // 64, 2]
# K scale cache:  [num_blocks, num_kv_heads, block_size // 16, head_dim // 64, 16, 2]
# V scale token (axis=0 quant): [cdiv(num_tokens, 64), num_kv_heads, head_dim, 2]
# V scale cache:  [num_blocks, num_kv_heads, head_dim // 16, block_size // 64, 16, 2]
MXFP_KV_SCALE_GROUP_SIZE = 64
MXFP_KV_SCALE_VALUES_PER_GROUP = 2
MXFP_KV_NZ_DIM_FRAG = 32
MXFP_K_SCALE_NZ_TOKEN_FRAG = 16
MXFP_V_SCALE_NZ_DIM_FRAG = 16
# Unified per-block scale bytes: num_kv_heads * block_size * head_dim / MXFP8_GROUP_SIZE (K and V).
MXFP8_GROUP_SIZE = 32
# E8M0 scale elements are always 1 byte in KV cache budgeting.
MXFP_SCALE_DTYPE_SIZE = 1


def validate_mxfp_k_scale_head_dim(head_dim: int) -> None:
    if head_dim % MXFP_KV_SCALE_GROUP_SIZE != 0:
        raise ValueError(
            f"C8_MXFP K scale cache requires head_dim divisible by {MXFP_KV_SCALE_GROUP_SIZE}, got {head_dim}."
        )


def validate_mxfp_v_scale_block_size(block_size: int) -> None:
    if block_size % MXFP_KV_SCALE_GROUP_SIZE != 0:
        raise ValueError(
            f"C8_MXFP V scale cache requires block_size divisible by {MXFP_KV_SCALE_GROUP_SIZE}, got {block_size}."
        )


def validate_mxfp_v_scale_head_dim(head_dim: int) -> None:
    if head_dim <= 0 or head_dim % MXFP_KV_NZ_DIM_FRAG:
        raise ValueError(f"MXFP V head_dim must be a positive multiple of 32, got {head_dim}.")


def mxfp_kv_scale_groups(head_dim: int) -> int:
    validate_mxfp_k_scale_head_dim(head_dim)
    return head_dim // MXFP_KV_SCALE_GROUP_SIZE


def mxfp_kv_block_scale_groups(block_size: int) -> int:
    validate_mxfp_v_scale_block_size(block_size)
    return block_size // MXFP_KV_SCALE_GROUP_SIZE


def mxfp_k_scale_page_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per block for k_scale cache."""
    validate_mxfp_k_scale_head_dim(head_dim)
    return num_kv_heads * block_size * head_dim // MXFP8_GROUP_SIZE


def mxfp_v_scale_page_bytes(num_kv_heads: int, block_size: int, head_dim: int) -> int:
    """Bytes per block for v_scale cache."""
    validate_mxfp_v_scale_block_size(block_size)
    return num_kv_heads * block_size * head_dim // MXFP8_GROUP_SIZE


def mxfp_k_scale_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int, int]:
    return (
        num_blocks,
        num_kv_heads,
        block_size // MXFP_K_SCALE_NZ_TOKEN_FRAG,
        mxfp_kv_scale_groups(head_dim),
        MXFP_K_SCALE_NZ_TOKEN_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )


def mxfp_v_scale_cache_shape(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[int, int, int, int, int, int]:
    validate_mxfp_v_scale_head_dim(head_dim)
    return (
        num_blocks,
        num_kv_heads,
        head_dim // MXFP_V_SCALE_NZ_DIM_FRAG,
        mxfp_kv_block_scale_groups(block_size),
        MXFP_V_SCALE_NZ_DIM_FRAG,
        MXFP_KV_SCALE_VALUES_PER_GROUP,
    )


def mxfp_kv_page_size_bytes(
    block_size: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    kv_dtype_size: int,
) -> int:
    """Bytes per KV cache page for C8_MXFP (FP8 K/V tensors + E8M0 scale caches)."""
    kv_bytes = block_size * num_kv_heads * (k_dim + v_dim) * kv_dtype_size
    scale_bytes = (
        mxfp_k_scale_page_bytes(num_kv_heads, block_size, k_dim)
        + mxfp_v_scale_page_bytes(num_kv_heads, block_size, v_dim)
    ) * MXFP_SCALE_DTYPE_SIZE
    return kv_bytes + scale_bytes


def mxfp_packet_section_sizes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int) -> tuple[int, int, int, int]:
    """Byte sizes in packet order (K, K_scale, V, V_scale)."""
    if num_kv_heads <= 0:
        raise ValueError("MXFP cache requires at least one KV head.")
    mxfp_v_scale_cache_shape(1, block_size, num_kv_heads, v_dim)
    return (
        num_kv_heads * block_size * k_dim,
        mxfp_k_scale_page_bytes(num_kv_heads, block_size, k_dim),
        num_kv_heads * block_size * v_dim,
        mxfp_v_scale_page_bytes(num_kv_heads, block_size, v_dim),
    )


def mxfp_packet_size_bytes(num_kv_heads: int, block_size: int, k_dim: int, v_dim: int) -> int:
    return sum(mxfp_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim))


def mxfp_packet_shapes_and_dtypes(
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
) -> tuple[KVCacheRuntimeShapes, tuple[torch.dtype, ...]]:
    """Describe PA_NZ components in physical packet order (K, K_scale, V, V_scale)."""
    prefix = (num_kernel_blocks, num_kv_heads)
    shapes = (
        (*prefix, k_dim // MXFP_KV_NZ_DIM_FRAG, block_size, MXFP_KV_NZ_DIM_FRAG),
        mxfp_k_scale_cache_shape(num_kernel_blocks, block_size, num_kv_heads, k_dim),
        (*prefix, v_dim // MXFP_KV_NZ_DIM_FRAG, block_size, MXFP_KV_NZ_DIM_FRAG),
        mxfp_v_scale_cache_shape(num_kernel_blocks, block_size, num_kv_heads, v_dim),
    )
    return shapes, (torch.float8_e4m3fn, torch.uint8, torch.float8_e4m3fn, torch.uint8)


def mxfp_cache_spec(spec: AttentionSpec) -> AttentionSpec:
    """Budget scales through upstream state_content_bytes, preserving real D."""
    k_dim, v_dim = spec.head_size, spec.head_size_v
    if spec.tokens_per_state != 1 or spec.num_heads != spec.num_kv_heads:
        raise ValueError("MXFP cache requires one stored state per token and one slot per KV head.")
    if spec.num_kv_heads <= 0:
        raise ValueError("MXFP cache requires at least one KV head.")
    validate_mxfp_k_scale_head_dim(k_dim)
    validate_mxfp_v_scale_head_dim(v_dim)
    # Hybrid page planning first computes the per-token cost with block_size=1.
    # PA_NZ block dimensions are validated when creating the runtime shapes.
    result = replace(
        spec, dtype=torch.float8_e4m3fn, state_content_bytes=k_dim + v_dim + (k_dim + v_dim) // MXFP8_GROUP_SIZE
    )
    if result.page_size_padded is not None and result.page_size_padded < result.unpadded_page_size_bytes:
        raise ValueError("MXFP padded page is smaller than its K/V and scale payload.")
    return result


def mxfp_paged_cache_views(
    raw_tensor: torch.Tensor,
    num_kernel_blocks: int,
    num_kv_heads: int,
    k_dim: int,
    v_dim: int,
    block_size: int,
    *,
    page_stride_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expose the four PA_NZ views in physical packet order without copying."""
    k_bytes, ks_bytes, v_bytes, vs_bytes = mxfp_packet_section_sizes(num_kv_heads, block_size, k_dim, v_dim)
    payload_bytes = k_bytes + ks_bytes + v_bytes + vs_bytes
    pitch = _page_pitch(raw_tensor, num_kernel_blocks, payload_bytes, page_stride_bytes, "MXFP")
    shapes, dtypes = mxfp_packet_shapes_and_dtypes(num_kernel_blocks, num_kv_heads, k_dim, v_dim, block_size)
    offsets = (0, k_bytes, k_bytes + ks_bytes, k_bytes + ks_bytes + v_bytes)
    return tuple(
        make_page_strided_cache_view(raw_tensor, shape, dtype, pitch, offset)
        for shape, dtype, offset in zip(shapes, dtypes, offsets, strict=True)
    )


def mxfp_cache_views_for_spec(raw_tensor: torch.Tensor, spec: AttentionSpec, kernel_block_size: int):
    """Translate scheduler pages (including padding) into kernel block views."""
    if kernel_block_size <= 0 or spec.block_size % kernel_block_size:
        raise ValueError("MXFP scheduler block must contain a whole number of kernel blocks.")
    ratio = spec.block_size // kernel_block_size
    page_bytes = spec.page_size_bytes
    if page_bytes % ratio or raw_tensor.numel() % page_bytes:
        raise ValueError("MXFP raw allocation and physical pitch must contain whole pages.")
    return mxfp_paged_cache_views(
        raw_tensor,
        raw_tensor.numel() // page_bytes * ratio,
        spec.num_kv_heads,
        spec.head_size,
        spec.head_size_v,
        kernel_block_size,
        page_stride_bytes=page_bytes // ratio,
    )


QFA_INT8_NZ_DIM_FRAG = 32


def qfa_int8_packet_section_sizes(num_kv_heads: int, block_size: int, head_dim: int) -> tuple[int, int, int]:
    """Element counts per paged packet in physical order: K, K_descale, V.

    K/V payloads live in the operator's PA_NZ 5-D shape
    ``(Bn, N, D//32, Bs, 32)``; the K descale is a ``(Bn, N, Bs)`` FP32
    section. All three are strided views over one raw allocation per layer.
    """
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


def qfa_int8_cache_spec(spec: AttentionSpec) -> AttentionSpec:
    """Budget the K descale into the page so the planner sizes the pool.

    Mirrors mxfp_cache_spec: keep the real D and the scheduler block size,
    raise ``state_content_bytes`` so the packet's extra FP32 section is
    accounted for in page_size_bytes.

    The packet geometry is validated here, at planning time, so unsupported
    shapes fail at startup instead of at the first cache write: the head
    size must be a multiple of the 32-byte lane width (the packet layout),
    and the KV head count and fragment count (head_size // 32) must be
    powers of two -- the latter comes from the scatter kernels' ``tl.arange``
    ranges, not from the attention operator itself.
    """
    from vllm_ascend.ops.triton.qfa_kv_scatter import _is_pow2

    num_frags = spec.head_size // 32
    if spec.head_size % 32 or not (_is_pow2(spec.num_kv_heads) and _is_pow2(num_frags)):
        raise ValueError(
            "QFA INT8 requires a multiple-of-32 head size (the packet's 32-byte "
            "lanes) and power-of-two KV head and fragment counts (head_size // 32, "
            "from the scatter kernels' tl.arange ranges, not the attention operator): "
            f"got heads={spec.num_kv_heads}, head_size={spec.head_size}."
        )
    packet_bytes = qfa_int8_page_size_bytes(spec.num_kv_heads, spec.block_size, spec.head_size)
    content_bytes = packet_bytes // (spec.block_size * spec.num_kv_heads)
    return replace(spec, dtype=torch.int8, state_content_bytes=content_bytes)


def qfa_int8_packet_shapes(
    num_kernel_blocks: int, num_kv_heads: int, head_dim: int, block_size: int
) -> KVCacheRuntimeShapes:
    nz_shape = (num_kernel_blocks, num_kv_heads, head_dim // QFA_INT8_NZ_DIM_FRAG, block_size, QFA_INT8_NZ_DIM_FRAG)
    descale_shape = (num_kernel_blocks, num_kv_heads, block_size, 1)
    return nz_shape, descale_shape, nz_shape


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
    - ``k_descale``: ``(Bn, N, Bs, 1)`` FP32 (trailing singleton keeps the
      per-block shape 3-D for MooncakeConnectorV2's standard HND dispatch)
    """
    k_elems, kd_elems, v_elems = qfa_int8_packet_section_sizes(num_kv_heads, block_size, head_dim)
    payload_bytes = k_elems + 4 * kd_elems + v_elems
    pitch = _page_pitch(raw_tensor, num_kernel_blocks, payload_bytes, page_stride_bytes, "QFA INT8")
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

    k_shape, kd_shape, v_shape = qfa_int8_packet_shapes(num_kernel_blocks, num_kv_heads, head_dim, block_size)
    return (
        make_page_strided_cache_view(raw_tensor, k_shape, torch.int8, pitch, 0),
        make_page_strided_cache_view(raw_tensor, kd_shape, torch.float32, pitch, k_elems),
        make_page_strided_cache_view(raw_tensor, v_shape, torch.int8, pitch, k_elems + 4 * kd_elems),
    )
