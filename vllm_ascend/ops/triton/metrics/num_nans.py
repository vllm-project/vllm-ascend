# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.utils import vllm_version_is


@triton.jit
def _num_nans_kernel(
    logits_ptr,
    logits_stride,
    num_nans_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    num_nans = 0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(logits_ptr + req_idx.to(tl.int64) * logits_stride + block, mask=mask, other=0)
        logits = logits.to(tl.float32)
        is_nan = tl.extra.cann.libdevice.isnan(logits).to(tl.int32)
        num_nans += tl.sum(is_nan).to(tl.int32)
    tl.store(num_nans_ptr + req_idx, num_nans)


def get_num_nans(logits: torch.Tensor, cu_num_logits: torch.Tensor | None = None) -> torch.Tensor:
    assert logits.ndim == 2, f"logits only support a 2D tensor now, but got shape {tuple(logits.shape)}"
    num_rows, vocab_size = logits.shape
    BLOCK_SIZE = 8192
    num_nans = torch.empty(num_rows, dtype=torch.int32, device=logits.device)
    _num_nans_kernel[(num_rows,)](
        logits,
        logits.stride(0),
        num_nans,
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    # TODO(vllm-project/vllm#65147): Drop the per-row return once the release reports per-request counts.
    if vllm_version_is("0.36.0"):
        return num_nans

    assert cu_num_logits is not None
    # Sum verification rows on device. Repeated boundaries give zero and trailing padding is ignored.
    prefix = torch.cat((num_nans.new_zeros(1), num_nans.cumsum(0, dtype=torch.int32)))
    boundaries = prefix.index_select(0, cu_num_logits)
    return boundaries[1:] - boundaries[:-1]
