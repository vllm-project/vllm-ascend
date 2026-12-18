# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Fused pure-spec PLE short-conv metadata refresh for Ascend.

The upstream PLE metadata builder materializes a block table, masks, query
boundaries and accepted counts with a series of small PyTorch ops. In the
steady-state uniform MTP decode batch those tensors are either constant or
depend on only ``seq_lens``, ``block_table`` and the accepted counts. Refresh
the graph-owned buffers in one Triton launch.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_BLOCK = 64


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_ple_spec_decode_kernel(
    block_table_ptr,
    seq_lens_ptr,
    accepted_ptr,
    state_indices_ptr,
    accepted_out_ptr,
    masks_out_ptr,
    num_reqs,
    block_table_stride_0,
    block_table_stride_1,
    seq_lens_stride,
    accepted_stride,
    BLOCK_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < num_reqs
    seq_len = tl.load(seq_lens_ptr + rows * seq_lens_stride, mask=valid, other=1)
    start = tl.maximum((seq_len - 1) // BLOCK_SIZE, 0)
    state = tl.load(
        block_table_ptr
        + rows.to(tl.int64) * block_table_stride_0
        + start.to(tl.int64) * block_table_stride_1,
        mask=valid,
        other=0,
    )
    tl.store(state_indices_ptr + rows, state.to(tl.int32), mask=valid)
    accepted = tl.load(accepted_ptr + rows * accepted_stride, mask=valid, other=1)
    tl.store(accepted_out_ptr + rows, accepted.to(tl.int32), mask=valid)
    # Single-query MTP rows are all spec-decodes; keep the persistent mask
    # buffer true for every row in this graph slice.
    tl.store(masks_out_ptr + rows, valid, mask=valid)


def _is_npu_tensor(tensor: object) -> bool:
    return isinstance(tensor, torch.Tensor) and tensor.device.type == "npu"


def prepare_ple_spec_decode_metadata_npu(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    accepted_tokens: torch.Tensor,
    state_indices_out: torch.Tensor,
    accepted_out: torch.Tensor,
    masks_out: torch.Tensor,
    num_reqs: int,
    block_size: int,
) -> bool:
    """Refresh the graph-owned PLE spec-decode tensors in one launch.

    Returns ``False`` without launching when the inputs do not satisfy the
    pure-spec align-mode contract so the caller can use the upstream builder
    path.
    """
    if not HAS_TRITON:
        return False
    if not isinstance(num_reqs, int) or isinstance(num_reqs, bool) or num_reqs <= 0:
        return False
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
        return False
    if not all(
        _is_npu_tensor(tensor)
        for tensor in (
            block_table,
            seq_lens,
            accepted_tokens,
            state_indices_out,
            accepted_out,
            masks_out,
        )
    ):
        return False
    if block_table.ndim != 2 or seq_lens.ndim != 1 or accepted_tokens.ndim != 1:
        return False
    if state_indices_out.ndim != 1 or accepted_out.ndim != 1 or masks_out.ndim != 1:
        return False
    if (
        block_table.shape[0] < num_reqs
        or block_table.shape[1] <= 0
        or seq_lens.shape[0] < num_reqs
        or accepted_tokens.shape[0] < num_reqs
        or state_indices_out.shape[0] < num_reqs
        or accepted_out.shape[0] < num_reqs
        or masks_out.shape[0] < num_reqs
    ):
        return False
    if (
        block_table.stride(0) <= 0
        or block_table.stride(1) <= 0
        or seq_lens.stride(0) < 0
        or accepted_tokens.stride(0) < 0
        or state_indices_out.stride(0) != 1
        or accepted_out.stride(0) != 1
        or masks_out.stride(0) != 1
    ):
        return False
    if (
        state_indices_out.dtype != torch.int32
        or accepted_out.dtype != torch.int32
        or masks_out.dtype != torch.bool
    ):
        return False
    grid = (triton.cdiv(num_reqs, _BLOCK),)
    _prepare_ple_spec_decode_kernel[grid](
        block_table,
        seq_lens,
        accepted_tokens,
        state_indices_out,
        accepted_out,
        masks_out,
        num_reqs,
        block_table.stride(0),
        block_table.stride(1),
        seq_lens.stride(0),
        accepted_tokens.stride(0),
        BLOCK_SIZE=block_size,
        BLOCK=_BLOCK,
        num_warps=1,
    )
    return True


__all__ = ["prepare_ple_spec_decode_metadata_npu"]
