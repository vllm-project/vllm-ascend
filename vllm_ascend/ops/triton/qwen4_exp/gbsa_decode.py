# SPDX-License-Identifier: Apache-2.0
"""Prepare sparse counts and the C8 visibility mask for fixed-width QSA decode."""

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import GBSA_COMPRESS_RATIO


@triton.jit
def _decode_counts_kernel(
    token_to_req,
    positions,
    seq_lens,
    counts,
    mask,
    ROWS: tl.constexpr,
    REQUESTS: tl.constexpr,
    HEADS: tl.constexpr,
    MAX_GROUPS: tl.constexpr,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.arange(0, BLOCK)
    valid = row < ROWS
    req = tl.load(token_to_req + row, valid, other=0).to(tl.int32)
    # Match PyTorch indexing for graph padding (-1 selects the last request).
    req = tl.where(req < 0, req + REQUESTS, req)
    pos = tl.load(positions + row, valid, other=-1).to(tl.int64)
    length = tl.load(seq_lens + req, valid & (req >= 0) & (req < REQUESTS), other=0).to(tl.int64)
    visible = tl.minimum(tl.maximum(pos + 1, 0), length).to(tl.int32)
    # GBSA handles the incomplete group outside the top-k budget.
    count = tl.minimum(visible // RATIO, MAX_GROUPS)
    for head in tl.static_range(HEADS):
        tl.store(counts + head * ROWS + row, count, valid)
    tl.store(mask + row, (pos >= 0) & (length > 0), valid)


def prepare_decode_counts(
    token_to_req: torch.Tensor, positions: torch.Tensor, seq_lens: torch.Tensor, num_kv_heads: int, max_groups: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Use one program for small decode batches. Return None for the PyTorch fallback."""
    rows = token_to_req.numel()
    device = token_to_req.device
    if not (
        0 < rows <= 2048
        and 0 < num_kv_heads <= 8
        and seq_lens.numel() > 0
        and positions.numel() == rows
        and device.type == "npu"
        and all(
            t.device == device and t.ndim == 1 and t.is_contiguous() and t.dtype in (torch.int32, torch.int64)
            for t in (token_to_req, positions, seq_lens)
        )
    ):
        return None
    counts = torch.empty((num_kv_heads, rows), device=device, dtype=torch.int32)
    mask = torch.empty((rows, 1, 1), device=device, dtype=torch.bool)
    _decode_counts_kernel[(1,)](
        token_to_req,
        positions,
        seq_lens,
        counts,
        mask,
        rows,
        seq_lens.numel(),
        num_kv_heads,
        max_groups,
        GBSA_COMPRESS_RATIO,
        max(64, triton.next_power_of_2(rows)),
    )
    return counts, mask
