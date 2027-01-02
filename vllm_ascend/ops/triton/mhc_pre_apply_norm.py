# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Apply the current mHC coefficients and normalize the collapsed residual."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _mhc_pre_apply_norm_kernel(state_ptr, pre_ptr, weight_ptr, out_ptr, eps, HIDDEN: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, HIDDEN)
    mixed = tl.zeros((HIDDEN,), dtype=tl.float32)
    for stream in tl.static_range(4):
        index = row * 4 + stream
        values = tl.load(state_ptr + index * HIDDEN + cols).to(tl.float32)
        mixed += values * tl.load(pre_ptr + index)
    # Match HcPre's BF16 output boundary before accumulating RMS in FP32.
    mixed = mixed.to(tl.bfloat16).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(mixed * mixed, axis=0) / HIDDEN + eps)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + cols, mixed * inv_rms * weight)


def mhc_pre_apply_norm(
    state: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor
) -> None:
    """Write current-mix RMSNorm into the private BF16 output of MegaMHC."""
    rows = state.shape[0]
    if (
        state.shape != (rows, 4, 4096)
        or pre.shape != (rows, 4)
        or weight.shape != (4096,)
        or out.shape != (rows, 4096)
        or not (state.dtype == weight.dtype == out.dtype == torch.bfloat16 and pre.dtype == torch.float32)
        or not all(t.is_contiguous() and t.device == state.device for t in (state, pre, weight, out))
    ):
        raise ValueError("Expected contiguous four-stream BF16 mHC inputs with FP32 coefficients and width 4096")
    if rows:
        _mhc_pre_apply_norm_kernel[(rows,)](state, pre, weight, out, eps, HIDDEN=4096)
