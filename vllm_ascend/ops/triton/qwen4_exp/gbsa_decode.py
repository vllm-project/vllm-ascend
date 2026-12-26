# SPDX-License-Identifier: Apache-2.0
"""Prepare sparse counts and the C8 visibility mask for fixed-width QSA decode."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO

_ROWS_PER_PROGRAM = 64
_MAX_INDEX = torch.iinfo(torch.int64).max


@triton.jit(
    do_not_specialize=["rows", "num_requests", "token_stride", "position_stride", "length_stride", "max_groups"]
)
def _decode_counts_kernel(
    token_to_req,
    positions,
    seq_lens,
    counts,
    mask,
    rows,
    num_requests,
    token_stride,
    position_stride,
    length_stride,
    max_groups,
    RATIO: tl.constexpr,
    MAX_INDEX: tl.constexpr,
    WRITE_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1).to(tl.int64)
    valid = row < rows
    req = tl.load(token_to_req + row * token_stride, valid, other=0)
    # Match PyTorch indexing for graph padding (-1 selects the last request).
    req = tl.where(req < 0, req + num_requests, req)
    valid_req = (req >= 0) & (req < num_requests)
    # Validate in the original integer width before forming an address.
    req = tl.where(valid_req, req, 0).to(tl.int64)
    pos = tl.load(positions + row * position_stride, valid, other=0)
    length = tl.load(seq_lens + req * length_stride, valid & valid_req, other=0)
    # Saturation also supports unsigned metadata without wrapping to negative.
    pos = tl.minimum(pos, MAX_INDEX - 1).to(tl.int64)
    length = tl.maximum(tl.minimum(length, MAX_INDEX).to(tl.int64), 0)
    visible = tl.minimum(tl.maximum(pos + 1, 0), length)
    # GBSA handles the incomplete group outside the top-k budget.
    count = tl.minimum(visible // RATIO, max_groups)
    tl.store(counts + head * rows + row, count, valid)
    if WRITE_MASK:
        if head == 0:
            tl.store(mask + row, (pos >= 0) & (length > 0), valid)


def prepare_decode_counts(
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_heads: int,
    max_groups: int,
    *,
    with_mask: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Prepare integer metadata, including strided views, in bounded row tiles.

    Row/head counts select the grid rather than restrict dispatch. Non-C8
    callers can omit the visibility mask allocation and stores.
    """
    rows = token_to_req.numel()
    device = token_to_req.device
    if not (
        rows > 0
        and num_kv_heads > 0
        and seq_lens.numel() > 0
        and positions.numel() == rows
        and device.type == "npu"
        and all(
            t.device == device
            and t.ndim == 1
            and not (t.is_floating_point() or t.is_complex() or t.is_quantized or t.dtype == torch.bool)
            for t in (token_to_req, positions, seq_lens)
        )
    ):
        return None
    counts = torch.empty((num_kv_heads, rows), device=device, dtype=torch.int32)
    mask = torch.empty((rows, 1, 1), device=device, dtype=torch.bool) if with_mask else None
    _decode_counts_kernel[(triton.cdiv(rows, _ROWS_PER_PROGRAM), num_kv_heads)](
        token_to_req,
        positions,
        seq_lens,
        counts,
        mask,
        rows,
        seq_lens.numel(),
        token_to_req.stride(0),
        positions.stride(0),
        seq_lens.stride(0),
        max_groups,
        GBSA_COMPRESS_RATIO,
        _MAX_INDEX,
        with_mask,
        _ROWS_PER_PROGRAM,
    )
    return counts, mask
