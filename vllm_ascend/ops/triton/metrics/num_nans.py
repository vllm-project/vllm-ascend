# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _num_nans_kernel(
    logits_ptr,
    logits_stride,
    cu_num_logits_ptr,
    num_nans_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    end = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64)
    num_nans = 0
    for row in range(start, end):
        for i in range(0, vocab_size, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < vocab_size
            logits = tl.load(logits_ptr + row * logits_stride + block, mask=mask, other=0)
            logits = logits.to(tl.float32)
            is_nan = tl.extra.cann.libdevice.isnan(logits).to(tl.int32)
            num_nans += tl.sum(is_nan).to(tl.int32)
    tl.store(num_nans_ptr + req_idx, num_nans)


def get_num_nans(logits: torch.Tensor, cu_num_logits: torch.Tensor | None = None) -> torch.Tensor:
    assert logits.ndim == 2, f"logits only support a 2D tensor now, but got shape {tuple(logits.shape)}"
    if cu_num_logits is None:
        # v0.36.0 counts NaNs per logits row, so each row is its own request.
        cu_num_logits = torch.arange(logits.shape[0] + 1, dtype=torch.int32, device=logits.device)
    num_reqs = cu_num_logits.shape[0] - 1
    vocab_size = logits.shape[1]
    BLOCK_SIZE = 8192
    num_nans = torch.empty(num_reqs, dtype=torch.int32, device=logits.device)
    _num_nans_kernel[(num_reqs,)](
        logits,
        logits.stride(0),
        cu_num_logits,
        num_nans,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return num_nans
