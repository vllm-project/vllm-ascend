# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Combine historical and causal FIA intervals using their log-normalizers."""

import torch

from ._jit import launch


def merge_history(a, la, b, lb, *, out=None):
    """Merge in FP32. A separate BF16 destination skips writing the last LSE."""
    rows = la.numel()
    if a.shape != b.shape or a.shape[-1] != 256 or a.numel() != rows * 256 or lb.numel() != rows:
        raise ValueError("Invalid NOVA-KV history tile geometry")
    if any(x.device != a.device for x in (la, b, lb)) or any(
        x.dtype not in (torch.float32, torch.bfloat16) for x in (a, b)
    ):
        raise ValueError("Expected NOVA-KV history on a single device with FP32 or BF16 outputs")
    final = out is not None
    if out is None:
        out = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    elif out.shape != a.shape or out.device != a.device or out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("NOVA-KV final merge requires a matching contiguous BF16 output")
    # The final specialization never touches this output. Use an existing read-only
    # vector in that slot instead of allocating another full history tensor.
    left = la.float().reshape(-1).contiguous()
    right = lb.float().reshape(-1).contiguous()
    lse = left if final else torch.empty_like(left)
    if rows:
        key = (str(a.dtype).split(".")[-1], str(b.dtype).split(".")[-1], final)
        args = (a.contiguous().view(-1, 256), left, b.contiguous().view(-1, 256), right, out.view(-1, 256), lse)
        launch("prefill_merge", "build_merge", key, args)
    return out, None if final else lse.view(la.shape)
