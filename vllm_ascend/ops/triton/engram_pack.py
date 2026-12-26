# SPDX-License-Identifier: Apache-2.0
"""Pack the runner's authoritative device hashes into one layer-major int32 D2H."""

from vllm.triton_utils import tl, triton


@triton.jit
def _pack(
    hashes,
    mask,
    output,
    rows,
    stride_t,
    stride_l,
    stride_c,
    C: tl.constexpr,
    FIRST: tl.constexpr,
    BASE0: tl.constexpr,
    BASE1: tl.constexpr,
    END0: tl.constexpr,
    END1: tl.constexpr,
    MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    layer = tl.program_id(1)
    token = i // C
    valid = i < rows
    value = tl.load(hashes + token * stride_t + layer * stride_l + (FIRST + i % C) * stride_c, mask=valid, other=-1)
    keep = (value >= 0) & (value < tl.where(layer == 0, END0, END1))
    if MASK:
        keep = keep & (tl.load(mask + token, mask=valid, other=False) != 0)
    packed = tl.where(keep, value + tl.where(layer == 0, BASE0, BASE1), -1)
    tl.store(output + layer * rows + i, packed, mask=valid)


def pack_rows(hashes, mask, output, col_start, col_count, bases, sizes):
    rows = hashes.size(0) * col_count
    if rows:
        _pack[(triton.cdiv(rows, 256), 2)](
            hashes,
            hashes if mask is None else mask,
            output,
            rows,
            *hashes.stride(),
            col_count,
            col_start,
            *bases,
            *sizes,
            mask is not None,
            256,
        )
