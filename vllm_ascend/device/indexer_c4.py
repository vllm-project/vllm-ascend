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

Enabled by ``--additional-config '{"enable_indexer_cache_hif4": true}'``
(HiFloat4) or ``--attention-config.indexer_kv_dtype mxfp4`` (MX).
"""

from __future__ import annotations

import torch
import torch_npu
from vllm.logger import logger

HIF4_QUANT_MODE = 6
"""quant_lightning_indexer_v2 mode 6: q/k packed HiFloat4 (uint8), scale float32."""

MXFP4_QUANT_MODE = 5
"""quant_lightning_indexer_v2 mode 5: q/k float4_e2m1, scale float8_e8m0."""

HIF4_BLOCK = 64
"""HiFloat4 microscaling block: one float32 scale per 64 values."""

MX_BLOCK = 32
"""MX microscaling block: one E8M0 scale per 32 values."""

PAD_SLOT_ID = -1
"""vLLM's padding slot: a row that must not address a live cache row."""

_logged_write = False


def _capturing() -> bool:
    """Whether the current NPU stream is being captured (ACLGraph).

    A diagnostic must never run inside a capture: the A6 runtime forbids host
    synchronization there and Dynamo rejects host callbacks. ``dsa_cann_ops``
    keeps the same probe for its stubs; this module stays a leaf and probes
    PTA directly instead of importing it.
    """
    probe = getattr(torch_npu.npu, "is_current_stream_capturing", None)
    if probe is None:
        return False
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - a probe must never break a cache write
        return False


def fp4_dtype():
    """The NPU FP4 dtype, or None when this torch_npu predates it."""
    return getattr(torch_npu, "float4_e2m1fn_x2", None)


def hif4_enabled() -> bool:
    """Whether the indexer cache uses the HiFloat4 format."""
    from vllm_ascend.ascend_config import get_ascend_config

    return bool(getattr(get_ascend_config(), "enable_indexer_cache_hif4", False))


def cache_format() -> str:
    """``"hif4"`` or ``"mxfp4"``, in that order of precedence."""
    return "hif4" if hif4_enabled() else "mxfp4"


def quant_mode() -> int:
    """The ``quant_lightning_indexer_v2`` quant mode of the live cache format."""
    return HIF4_QUANT_MODE if cache_format() == "hif4" else MXFP4_QUANT_MODE


def enabled(vllm_config=None) -> bool:
    """Whether the indexer cache should use C4 on this process."""
    if hif4_enabled():
        return True
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config

            vllm_config = get_current_vllm_config()
        except Exception:  # noqa: BLE001 - config is optional for pure tensor helpers
            return False
    attention_config = getattr(vllm_config, "attention_config", None)
    return getattr(attention_config, "indexer_kv_dtype", None) == "mxfp4"


def log_spec(head_dim: int, block_size: int, page_bytes: int) -> None:
    """Announce the C4 plane once so a serve log shows which layout is live."""
    if cache_format() == "hif4":
        detail = f"{head_dim // 2} B values + {scale_dim(head_dim)} x 4 B float32 scales"
    else:
        detail = f"{head_dim // 2} B values + {scale_dim(head_dim)} B E8M0"
    logger.info(
        "[DSV4-C4] indexer cache: %s, %d-byte rows (head_dim=%d: %s), page=%d B per %d slots",
        cache_format().upper(),
        row_bytes(head_dim),
        head_dim,
        detail,
        page_bytes,
        block_size,
    )


def scale_dim(head_dim: int) -> int:
    """Scales per row: one per HiFloat4 (64) or MX (32) block."""
    block = HIF4_BLOCK if cache_format() == "hif4" else MX_BLOCK
    return head_dim // block


def scale_bytes(head_dim: int) -> int:
    """Bytes of scales per row: float32 for HiFloat4, one E8M0 byte for MX."""
    return scale_dim(head_dim) * (4 if cache_format() == "hif4" else 1)


def row_bytes(head_dim: int) -> int:
    """Packed 4-bit values plus their scales for one row."""
    return head_dim // 2 + scale_bytes(head_dim)


def scale_dtype():
    """The scale dtype the cache plane and the delivered op expect."""
    return torch.float32 if cache_format() == "hif4" else torch.float8_e8m0fnu


def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., head_dim]`` activations to packed 4-bit + scales.

    HiFloat4 returns ``([..., head_dim // 2] uint8, [..., head_dim // 64] float32)``;
    MX returns ``([..., head_dim // 2] uint8, [..., head_dim // 64, 2] e8m0)``.
    """
    if cache_format() == "hif4":
        from vllm_ascend.quantization.utils import hif4_dynamic_quant

        head_dim = x.shape[-1]
        if head_dim % HIF4_BLOCK:
            raise ValueError(f"indexer head dim {head_dim} is not a multiple of the HiFloat4 block {HIF4_BLOCK}")
        values, scales = hif4_dynamic_quant(x.reshape(-1, head_dim), axis=-1)
        return (
            values.view(*x.shape[:-1], head_dim // 2),
            scales.reshape(*x.shape[:-1], scale_dim(head_dim)),
        )

    dst = fp4_dtype()
    if dst is None:
        raise RuntimeError("torch_npu.float4_e2m1fn_x2 is unavailable; cannot build an indexer C4 cache")
    if x.shape[-1] % MX_BLOCK:
        raise ValueError(f"indexer head dim {x.shape[-1]} is not a multiple of the MX block {MX_BLOCK}")
    values, scales = torch_npu.npu_dynamic_mx_quant(x, dst_type=dst)
    if values.dtype != torch.uint8:
        values = values.view(torch.uint8)
    scales = scales.view(*x.shape[:-1], scale_dim(x.shape[-1]) // 2, 2)
    if scales.dtype != torch.float8_e8m0fnu:
        scales = scales.view(torch.float8_e8m0fnu)
    return values, scales


def scale_view_for_cache(scales: torch.Tensor) -> torch.Tensor:
    """Flatten ``[..., d/64, 2]`` MX scales to the ``[..., d/32]`` cache layout."""
    if cache_format() == "hif4":
        return scales
    return scales.reshape(*scales.shape[:-2], scales.shape[-2] * scales.shape[-1])


def scale_view_for_op(cache_scales: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`scale_view_for_cache` for the MX cache; HiFloat4 is a pass-through."""
    if cache_format() == "hif4":
        return cache_scales
    return cache_scales.reshape(*cache_scales.shape[:-1], cache_scales.shape[-1] // 2, 2)


def _scatter(rows: torch.Tensor, slot_mapping: torch.Tensor, flat: torch.Tensor) -> None:
    """Byte-level scatter into a ``[blocks, block_size, ...]`` paged cache.

    The packed DeepSeek-V4 cache planes are views with a page offset, so they
    are not contiguous and cannot be flattened with ``view(-1, width)``; the
    two paged dimensions are addressed directly instead. Byte-typed planes are
    written through a uint8 view (E8M0 has no index kernel); float32 scale
    planes are written directly. Both go through indexed assignment because
    ``index_copy_`` is a no-op stub in the A6 simulator.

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
    global _logged_write
    slots = slot_mapping.reshape(-1).to(torch.int64)
    source = flat.reshape(-1, *rows.shape[2:])
    if not _logged_write and not _capturing():
        logger.info(
            "[DSV4-C4] cache write: cache=%s %s, scale=%s, slots=%d",
            tuple(rows.shape),
            rows.dtype,
            scales_dtype_name(),
            slots.numel(),
        )
        _logged_write = True
    if rows.dtype == torch.uint8:
        source = source.view(torch.uint8) if source.dtype != torch.uint8 else source
    else:
        source = source.to(rows.dtype)
    valid = slots >= 0
    head = torch.where(slots[:1] >= 0, slots[:1], torch.zeros_like(slots[:1]))
    safe = torch.where(valid, slots, head.expand_as(slots))
    keep = valid.reshape((valid.shape[0],) + (1,) * (source.ndim - 1))
    source = torch.where(keep, source, source[:1].expand_as(source))
    rows[safe // rows.shape[1], safe % rows.shape[1]] = source


def scales_dtype_name() -> str:
    """``"e8m0"`` / ``"f32"`` -- what the one-time cache-write log says."""
    return "f32" if cache_format() == "hif4" else "e8m0"


def scatter_scales(scale_cache: torch.Tensor, slot_mapping: torch.Tensor, scales: torch.Tensor) -> None:
    """Write only the scales, for the split (part1/part3) scatter path."""
    _scatter(scale_cache, slot_mapping, scale_view_for_cache(scales))


def scatter_rows(
    k_cache: torch.Tensor,
    scale_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor | None,
) -> None:
    """Write packed rows (and their scales) into the paged indexer cache.

    ``k_cache`` is ``[blocks, block_size, 1, head_dim // 2]`` and every row is
    addressed by ``slot_mapping``. Torch indexing keeps this path independent
    of the delivered ``scatter_nd_update`` dtype restrictions; the rows are one
    byte wide, so the writes stay contiguous per token.
    """
    _scatter(k_cache, slot_mapping, values)
    if scale_cache is not None and scales is not None:
        scatter_scales(scale_cache, slot_mapping, scales)
