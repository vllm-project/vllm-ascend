# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static V-scale writes shared by native QSA MX stores and cold refills."""

import torch
from vllm.triton_utils import tl, triton

from .qsa_layout import MX_SCALE_PACK_SIZE, MX_V_SCALE_TILES, MXFP8_HEAD_DIM

_SCALE_PACK = tl.constexpr(MX_SCALE_PACK_SIZE)
_TILES = tl.constexpr(MX_V_SCALE_TILES)


@triton.jit
def store_mx_v_scale(channels, page, head, DIM: tl.constexpr, HEADS: tl.constexpr, HND: tl.constexpr):
    # A static E8M0 scale repeats for each channel in every pair of groups.
    scales = tl.load(channels + head * DIM + tl.arange(0, DIM))
    pairs = tl.join(scales, scales).reshape(DIM * _SCALE_PACK)
    offsets = tl.arange(0, DIM * _SCALE_PACK)
    for tile in tl.static_range(_TILES):
        index = head * _TILES + tile if HND else tile * HEADS + head
        tl.store(page + index * DIM * _SCALE_PACK + offsets, pairs)


def resolve_mx_v_scale_stride(
    key: torch.Tensor,
    pages: int,
    v_scale: torch.Tensor | None,
    v_scale_cache: torch.Tensor | None,
    *,
    is_hnd: bool,
    mxfp4: bool,
) -> int:
    """Return the V-scale page stride in bytes, or zero when writes are disabled."""
    if v_scale is None and v_scale_cache is None:
        return 0
    _, heads, dim = key.shape
    # The packed C4 store writes one scale plane per page without a head
    # offset. This restriction does not apply to ordinary C4 quantization.
    if mxfp4 and (is_hnd or heads != 1 or dim != MXFP8_HEAD_DIM):
        raise ValueError(f"HiSparse MXFP4 V scales require single-head native D{MXFP8_HEAD_DIM} pages")
    axes = (heads, MX_V_SCALE_TILES) if is_hnd else (MX_V_SCALE_TILES, heads)
    page_bytes = MX_V_SCALE_TILES * heads * dim * MX_SCALE_PACK_SIZE
    if (
        v_scale is None
        or v_scale_cache is None
        or v_scale.numel() != heads * dim
        or v_scale_cache.shape != (pages, *axes, dim, MX_SCALE_PACK_SIZE)
        or v_scale.device != key.device
        or v_scale_cache.device != key.device
        or v_scale.element_size() != 1
        or v_scale_cache.element_size() != 1
        or not v_scale.is_contiguous()
        or not v_scale_cache[:1].is_contiguous()
        or ((mxfp4 or pages > 1) and v_scale_cache.stride(0) < page_bytes)
    ):
        raise ValueError("QSA MX requires per-channel V scales and disjoint, contiguous V scale pages")
    # Single-page MXFP8 views can have an arbitrary leading stride.
    return v_scale_cache.stride(0) if mxfp4 or pages > 1 else page_bytes
