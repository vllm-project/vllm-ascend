# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare shared native V4.1 C2 sequence-length metadata."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


@triton.jit(do_not_specialize=["num_reqs", "num_actual_reqs"])
def _c2_batch_lengths_kernel(
    source_ptr,
    seq_lens_ptr,
    cache_lens_ptr,
    residual_ptr,
    num_reqs,
    num_actual_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = rows < num_reqs
    lengths = tl.load(source_ptr + rows, mask=valid & (rows < num_actual_reqs), other=0)
    tl.store(seq_lens_ptr + rows, lengths, mask=valid)
    tl.store(cache_lens_ptr + rows, lengths >> 1, mask=valid)
    tl.store(residual_ptr + rows, lengths & 1, mask=valid)


def try_build_c2_batch_lengths(
    source: torch.Tensor,
    seq_lens: torch.Tensor,
    cache_lens: torch.Tensor,
    residual: torch.Tensor,
    num_actual_reqs: int,
) -> bool:
    """Refresh three persistent int32 vectors, or decline without writing."""
    num_reqs = seq_lens.numel()
    tensors = (source, seq_lens, cache_lens, residual)
    if (
        not HAS_TRITON
        or source.device.type != "npu"
        or num_reqs == 0
        or not 0 <= num_actual_reqs <= num_reqs
        or source.numel() < num_reqs
        or cache_lens.shape != seq_lens.shape
        or residual.shape != seq_lens.shape
        or not all(
            tensor.device == source.device
            and tensor.dtype == torch.int32
            and tensor.ndim == 1
            and tensor.is_contiguous()
            for tensor in tensors
        )
        or not get_current_hardware_profile().supports(HardwareCapability.DSV41_C2_BATCH_LENGTHS)
    ):
        return False
    block_size = 64
    _c2_batch_lengths_kernel[(triton.cdiv(num_reqs, block_size),)](
        source, seq_lens, cache_lens, residual, num_reqs, num_actual_reqs, BLOCK_SIZE=block_size
    )
    return True
