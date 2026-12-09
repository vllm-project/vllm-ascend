# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TurboQuant-4bit unpack + scatter for the DSA V4.1 KV shadow plane.

The reference path materialises the selected 258-byte slots with advanced
indexing, dequantises them through two 4-bit centroid gathers and finally
scatters the BF16 result into the shadow page.  At one pass per layer per
decode step that costs milliseconds because every element of the dequantised
tile performs a table lookup.

This kernel keeps the whole chain in registers: one program expands one
(page, row) slot, reads the 256 code bytes with a single coalesced load,
computes both nibbles arithmetically and writes the interleaved BF16 row.
The 16 Lloyd-Max centroids are compile-time constants, which removes the
per-element gather that dominated the reference implementation.

Both tensors may be strided views of a larger KV buffer, so the page/row
strides are passed at run time instead of assuming dense layout.
"""

import torch
from vllm.triton_utils import tl, triton


def _cent_consts(centroids: torch.Tensor | tuple[float, ...]) -> tuple:
    if isinstance(centroids, tuple):
        values = centroids
    else:
        values = tuple(float(v) for v in centroids.detach().to("cpu").tolist())
    if len(values) != 16:
        raise ValueError(f"TurboQuant expects 16 centroids, got {len(values)}")
    return values


@triton.jit
def _lut(code,
         c0: tl.constexpr, c1: tl.constexpr, c2: tl.constexpr, c3: tl.constexpr,
         c4: tl.constexpr, c5: tl.constexpr, c6: tl.constexpr, c7: tl.constexpr,
         c8: tl.constexpr, c9: tl.constexpr, c10: tl.constexpr, c11: tl.constexpr,
         c12: tl.constexpr, c13: tl.constexpr, c14: tl.constexpr, c15: tl.constexpr):
    v = tl.where(code == 0, c0, c1)
    v = tl.where(code == 1, c1, v)
    v = tl.where(code == 2, c2, v)
    v = tl.where(code == 3, c3, v)
    v = tl.where(code == 4, c4, v)
    v = tl.where(code == 5, c5, v)
    v = tl.where(code == 6, c6, v)
    v = tl.where(code == 7, c7, v)
    v = tl.where(code == 8, c8, v)
    v = tl.where(code == 9, c9, v)
    v = tl.where(code == 10, c10, v)
    v = tl.where(code == 11, c11, v)
    v = tl.where(code == 12, c12, v)
    v = tl.where(code == 13, c13, v)
    v = tl.where(code == 14, c14, v)
    return tl.where(code == 15, c15, v)


@triton.jit(do_not_specialize=["count", "spage", "srow", "dpage", "drow"])
def _tq4_unpack_scatter(
    packed_ptr,        # *uint8
    packed_u16_ptr,    # *uint16 view of the same buffer
    shadow_ptr,        # *bf16
    gather_ptr,        # *int64
    scatter_ptr,       # *int64
    row_ptr,           # *int64
    count,
    spage,             # page stride in uint8 elements
    srow,              # row stride in uint8 elements
    dpage,             # page stride in bf16 elements
    drow,              # row stride in bf16 elements
    c0: tl.constexpr, c1: tl.constexpr, c2: tl.constexpr, c3: tl.constexpr,
    c4: tl.constexpr, c5: tl.constexpr, c6: tl.constexpr, c7: tl.constexpr,
    c8: tl.constexpr, c9: tl.constexpr, c10: tl.constexpr, c11: tl.constexpr,
    c12: tl.constexpr, c13: tl.constexpr, c14: tl.constexpr, c15: tl.constexpr,
    CODE_BYTES: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= count:
        return
    src = tl.load(gather_ptr + pid)
    dst = tl.load(scatter_ptr + pid)
    row = tl.load(row_ptr + pid)
    src_base = src * spage + row * srow
    dst_base = dst * dpage + row * drow

    cols = tl.arange(0, CODE_BYTES)
    byte = tl.load(packed_ptr + src_base + cols).to(tl.int32)
    scale_bits = tl.load(packed_u16_ptr + (src_base + CODE_BYTES) // 2)
    scale = scale_bits.to(tl.float16, bitcast=True).to(tl.float32)

    lo = _lut(byte & 0x0F, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15)
    hi = _lut((byte >> 4) & 0x0F, c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15)
    tl.store(shadow_ptr + dst_base + 2 * cols, (lo * scale).to(tl.bfloat16))
    tl.store(shadow_ptr + dst_base + 2 * cols + 1, (hi * scale).to(tl.bfloat16))


def can_use_fused(packed: torch.Tensor, shadow: torch.Tensor) -> bool:
    slot = int(packed.shape[-1])
    head_dim = int(shadow.shape[-1])
    reasons = []
    if packed.device.type != "npu" or shadow.device.type != "npu":
        reasons.append("not-npu")
    if packed.dtype != torch.uint8:
        reasons.append(f"packed-dtype={packed.dtype}")
    if shadow.dtype != torch.bfloat16:
        reasons.append(f"shadow-dtype={shadow.dtype}")
    if slot % 2 or head_dim != 2 * (slot - 2):
        reasons.append(f"geometry slot={slot} head_dim={head_dim}")
    if head_dim & (head_dim - 1):
        reasons.append("head-dim-not-pow2")
    if packed.stride(-1) != 1:
        reasons.append(f"packed-inner-stride={packed.stride(-1)}")
    if shadow.stride(-1) != 1:
        reasons.append(f"shadow-inner-stride={shadow.stride(-1)}")
    if (packed.stride(1) % 2) or (packed.stride(0) % 2):
        reasons.append(f"odd-page-stride={packed.stride(0)} row={packed.stride(1)}")
    if reasons:
        return False
    return True


def tq4_unpack_scatter(
    packed: torch.Tensor,
    gather_page: torch.Tensor,
    scatter_page: torch.Tensor,
    row_ids: torch.Tensor,
    shadow: torch.Tensor,
    centroids: torch.Tensor | tuple[float, ...],
) -> None:
    """Expand the selected TQ4 slots straight into ``shadow``."""
    count = int(gather_page.numel())
    if count == 0:
        return
    slot = int(packed.shape[-1])
    cent = _cent_consts(centroids)
    _tq4_unpack_scatter[(count,)](
        packed, packed.view(torch.uint16), shadow,
        gather_page, scatter_page, row_ids, count,
        int(packed.stride(0)), int(packed.stride(1)),
        int(shadow.stride(0)), int(shadow.stride(1)),
        *cent, slot - 2,
    )
