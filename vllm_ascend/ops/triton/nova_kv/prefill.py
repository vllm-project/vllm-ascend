# SPDX-License-Identifier: Apache-2.0
"""Online merge of contiguous history tiles returned by Ascend FIA."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _merge_kernel(A, LA, B, LB, OUT, LSE, ROWS, D: tl.constexpr, TILE: tl.constexpr):
    r = tl.program_id(0) * TILE + tl.arange(0, TILE)
    off = r[:, None] * D + tl.arange(0, D)[None, :]
    la = tl.load(LA + r, r < ROWS, -float("inf")).to(tl.float32)
    lb = tl.load(LB + r, r < ROWS, -float("inf")).to(tl.float32)
    maximum = tl.maximum(la, lb)
    valid = maximum != -float("inf")
    shift = tl.where(valid, maximum, 0.0)
    wa = tl.exp(la - shift)
    wb = tl.exp(lb - shift)
    denom = tl.where(valid, wa + wb, 1.0)
    a = tl.load(A + off, r[:, None] < ROWS, 0.0).to(tl.float32)
    b = tl.load(B + off, r[:, None] < ROWS, 0.0).to(tl.float32)
    out = (a * wa[:, None] + b * wb[:, None]) / denom[:, None]
    tl.store(OUT + off, out, r[:, None] < ROWS)
    tl.store(LSE + r, maximum + tl.log(denom), r < ROWS)


def merge_history(a, la, b, lb):
    """Merge contiguous attention tiles with one FP32 log-normalizer per row."""
    rows = la.numel()
    if a.shape != b.shape or a.shape[-1] != 256 or a.numel() != rows * 256 or lb.numel() != rows:
        raise ValueError("Invalid NOVA-KV history tile geometry")
    out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    lse = torch.empty(la.shape, dtype=torch.float32, device=a.device)
    if rows:
        _merge_kernel[(triton.cdiv(rows, 16),)](
            a.contiguous(),
            la.contiguous(),
            b.contiguous(),
            lb.contiguous(),
            out,
            lse,
            rows,
            256,
            16,
            compile_mode="simd",
            num_stages=1,
            enable_auto_bind_sub_block=False,
        )
    return out, lse
