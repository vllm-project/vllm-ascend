# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
"""DeepSeek-V4 indexer KV cache in C4 (4-bit) form.

Two 4-bit cache formats are supported. ``hif4`` is the HiFloat4 cache this
feature delivers: packed HiFloat4 values with a float32 dequant scale per 64
values, 72 bytes per 128-wide token row. ``mxfp4`` is the earlier MX variant
(packed E2M1 values, one E8M0 scale per 32 values, 68 bytes per row).

Q is quantized per call with the same format as the cache; the indexer's own
projections stay in their checkpoint precision (bf16, or MXFP8 in a quantized
checkpoint), so this path never needs a re-quantized weight checkpoint -- only
the per-call ``weights`` tensor is cast to float32, which is what
``quant_lightning_indexer`` requires for both 4-bit modes.

Both formats are selected by ``attention_config.indexer_kv_dtype``: ``hif4``
for HiFloat4 and ``mxfp4`` for MX, on the DeepSeek-V4 compressed-cache
platform.
"""

from __future__ import annotations

import torch
import torch_npu

HIF4_QUANT_MODE = 6
"""quant_lightning_indexer_v2 mode 6: q/k packed HiFloat4 (uint8), scale float32."""

MXFP4_QUANT_MODE = 5
"""quant_lightning_indexer_v2 mode 5: q/k float4_e2m1, scale float8_e8m0."""

HIF4_BLOCK = 64
"""HiFloat4 microscaling block: one float32 scale per 64 values."""

MX_BLOCK = 32
"""MX microscaling block: one E8M0 scale per 32 values."""

C4_INDEXER_KV_DTYPES = ("hif4", "mxfp4")
"""The ``indexer_kv_dtype`` values that select an indexer C4 cache."""

PAD_SLOT_ID = -1
"""vLLM's padding slot: a row that must not address a live cache row."""


def fp4_dtype():
    """The NPU FP4 dtype, or None when this torch_npu predates it."""
    return getattr(torch_npu, "float4_e2m1fn_x2", None)


def _current_indexer_kv_dtype() -> str | None:
    """Read ``indexer_kv_dtype`` from the active vLLM config, if any."""
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return None
    attention_config = getattr(vllm_config, "attention_config", None)
    return getattr(attention_config, "indexer_kv_dtype", None)


def _indexer_kv_dtype(vllm_config=None) -> str | None:
    if vllm_config is not None:
        attention_config = getattr(vllm_config, "attention_config", None)
        return getattr(attention_config, "indexer_kv_dtype", None)
    return _current_indexer_kv_dtype()


def hif4_enabled(vllm_config=None) -> bool:
    """Whether the DeepSeek-V4 indexer selects HiFloat4 via its attention config."""
    return _indexer_kv_dtype(vllm_config) == "hif4"


def cache_format(vllm_config=None, *, force_hif4: bool = False) -> str:
    """The C4 format selected by ``attention_config.indexer_kv_dtype``.

    ``force_hif4`` lets a caller whose cache is selected outside that config
    (GLM-Next's ``enable_indexer_cache_hif4`` switch) reuse this helper
    without changing the format observed by DeepSeek-V4.
    """
    return "hif4" if force_hif4 or hif4_enabled(vllm_config) else "mxfp4"


def quant_mode(vllm_config=None, *, force_hif4: bool = False) -> int:
    """The ``quant_lightning_indexer_v2`` quant mode of the live cache format."""
    return HIF4_QUANT_MODE if cache_format(vllm_config, force_hif4=force_hif4) == "hif4" else MXFP4_QUANT_MODE


def enabled(vllm_config=None) -> bool:
    """Whether the indexer cache should use C4 on this process."""
    return _indexer_kv_dtype(vllm_config) in C4_INDEXER_KV_DTYPES


def scale_dim(head_dim: int, vllm_config=None, *, force_hif4: bool = False) -> int:
    """Scales per row: one per HiFloat4 (64) or MX (32) block."""
    block = HIF4_BLOCK if cache_format(vllm_config, force_hif4=force_hif4) == "hif4" else MX_BLOCK
    return head_dim // block


def scale_bytes(head_dim: int, vllm_config=None, *, force_hif4: bool = False) -> int:
    """Bytes of scales per row: float32 for HiFloat4, one E8M0 byte for MX."""
    return scale_dim(head_dim, vllm_config, force_hif4=force_hif4) * (
        4 if cache_format(vllm_config, force_hif4=force_hif4) == "hif4" else 1
    )


def row_bytes(head_dim: int, vllm_config=None, *, force_hif4: bool = False) -> int:
    """Packed 4-bit values plus their scales for one row."""
    return head_dim // 2 + scale_bytes(head_dim, vllm_config, force_hif4=force_hif4)


def scale_dtype(vllm_config=None, *, force_hif4: bool = False):
    """The scale dtype the cache plane and the delivered op expect."""
    return torch.float32 if cache_format(vllm_config, force_hif4=force_hif4) == "hif4" else torch.float8_e8m0fnu


def quantize(x: torch.Tensor, vllm_config=None, *, force_hif4: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., head_dim]`` activations to packed 4-bit + scales.

    HiFloat4 returns ``([..., head_dim // 2] uint8, [..., head_dim // 64] float32)``;
    MX returns ``([..., head_dim // 2] uint8, [..., head_dim // 64, 2] e8m0)``.
    """
    if cache_format(vllm_config, force_hif4=force_hif4) == "hif4":
        from vllm_ascend.quantization.utils import hif4_dynamic_quant

        head_dim = x.shape[-1]
        if head_dim % HIF4_BLOCK:
            raise ValueError(f"indexer head dim {head_dim} is not a multiple of the HiFloat4 block {HIF4_BLOCK}")
        values, scales = hif4_dynamic_quant(x.reshape(-1, head_dim), axis=-1)
        return (
            values.view(*x.shape[:-1], head_dim // 2),
            scales.reshape(*x.shape[:-1], scale_dim(head_dim, vllm_config, force_hif4=force_hif4)),
        )

    dst = fp4_dtype()
    if dst is None:
        raise RuntimeError("torch_npu.float4_e2m1fn_x2 is unavailable; cannot build an indexer C4 cache")
    if x.shape[-1] % MX_BLOCK:
        raise ValueError(f"indexer head dim {x.shape[-1]} is not a multiple of the MX block {MX_BLOCK}")
    values, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=dst)
    if values.dtype != torch.uint8:
        values = values.view(torch.uint8)
    scales = scales.view(*x.shape[:-1], scale_dim(x.shape[-1], vllm_config, force_hif4=force_hif4) // 2, 2)
    if scales.dtype != torch.float8_e8m0fnu:
        scales = scales.view(torch.float8_e8m0fnu)
    return values, scales


def scale_view_for_cache(scales: torch.Tensor, vllm_config=None, *, force_hif4: bool = False) -> torch.Tensor:
    """Flatten ``[..., d/64, 2]`` MX scales to the ``[..., d/32]`` cache layout."""
    if cache_format(vllm_config, force_hif4=force_hif4) == "hif4":
        return scales
    return scales.reshape(*scales.shape[:-2], scales.shape[-2] * scales.shape[-1])


def scale_view_for_op(cache_scales: torch.Tensor, vllm_config=None, *, force_hif4: bool = False) -> torch.Tensor:
    """Inverse of :func:`scale_view_for_cache` for the MX cache; HiFloat4 is a pass-through."""
    if cache_format(vllm_config, force_hif4=force_hif4) == "hif4":
        return cache_scales
    return cache_scales.reshape(*cache_scales.shape[:-1], cache_scales.shape[-1] // 2, 2)


def _scatter(rows: torch.Tensor, slot_mapping: torch.Tensor, flat: torch.Tensor) -> None:
    """Byte-level scatter into a ``[blocks, block_size, ...]`` paged cache.

    The packed DeepSeek-V4 cache planes are views with a page offset, so they
    are not contiguous and cannot be flattened with ``view(-1, width)``; the
    two paged dimensions are addressed directly instead. Byte-typed planes
    (packed uint8 values and E8M0 scales) are written through a uint8 view
    because E8M0 has no index kernel; float32 scale planes are written
    directly. Both go through indexed assignment instead of ``index_copy_``.

    ``PAD_SLOT_ID`` (-1) rows are redirected, not wrapped: torch floor-divides
    -1 into block -1, offset ``block_size - 1``, which silently overwrites a
    live row of the last block. Full-graph replay keeps exactly those slots in
    the mapping (``dsa_v1`` documents that the padded tail carries them) and the
    delivered compress epilog skips negative slots inside its kernel, so they
    must not address the cache here either.

    The redirection reuses the first row: padding rows are aimed at the same
    slot as row 0 and carry row 0's own bytes, so duplicate destinations write
    identical data -- whichever assignment wins, the result is the same -- and
    no other slot is touched. Row 0 is a real token because real tokens precede
    the padded tail; a batch whose first row is itself padding cannot be
    repaired here and is not produced by the scheduler.
    """
    slots = slot_mapping.reshape(-1).to(torch.int64)
    source = flat.reshape(-1, *rows.shape[2:])
    if rows.dtype in (torch.uint8, torch.float8_e8m0fnu):
        if rows.dtype != torch.uint8:
            rows = rows.view(torch.uint8)
        if source.dtype != torch.uint8:
            source = source.view(torch.uint8)
    else:
        source = source.to(rows.dtype)
    valid = slots >= 0
    head = torch.where(slots[:1] >= 0, slots[:1], torch.zeros_like(slots[:1]))
    safe = torch.where(valid, slots, head.expand_as(slots))
    keep = valid.reshape((valid.shape[0],) + (1,) * (source.ndim - 1))
    source = torch.where(keep, source, source[:1].expand_as(source))
    rows[safe // rows.shape[1], safe % rows.shape[1]] = source


def scatter_scales(
    scale_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    scales: torch.Tensor,
    *,
    vllm_config=None,
    force_hif4: bool = False,
) -> None:
    """Write only the scales, for the split (part1/part3) scatter path."""
    _scatter(
        scale_cache,
        slot_mapping,
        scale_view_for_cache(scales, vllm_config, force_hif4=force_hif4),
    )


def scatter_rows(
    k_cache: torch.Tensor,
    scale_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor | None,
    *,
    vllm_config=None,
    force_hif4: bool = False,
) -> None:
    """Write packed rows (and their scales) into the paged indexer cache.

    ``k_cache`` is ``[blocks, block_size, 1, head_dim // 2]`` and every row is
    addressed by ``slot_mapping``. Torch indexing keeps this path independent
    of the delivered ``scatter_nd_update`` dtype restrictions; the rows are one
    byte wide, so the writes stay contiguous per token.
    """
    _scatter(k_cache, slot_mapping, values)
    if scale_cache is not None and scales is not None:
        scatter_scales(
            scale_cache,
            slot_mapping,
            scales,
            vllm_config=vllm_config,
            force_hif4=force_hif4,
        )
