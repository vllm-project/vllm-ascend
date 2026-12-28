# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Gather each Mamba group's physical state indices into its persistent output."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_reqs"])
def _aligned_indices_kernel(
    table_ptrs,
    seq_lens,
    output,
    table_stride: tl.int64,
    seq_stride: tl.constexpr,
    num_reqs,
    MAX_REQS: tl.constexpr,
    STATE_SLOTS: tl.constexpr,
    CACHE_BLOCK_SIZE: tl.constexpr,
):
    # One program owns one (request, group) pair. Keep every indirect access
    # scalar: TritonToUnstructure on Ascend cannot lower a runtime table
    # address that is splatted or otherwise converted into a pointer tensor.
    row = tl.program_id(0)
    group = tl.program_id(1)
    if row < num_reqs:
        length = tl.load(seq_lens + row * seq_stride)
        first_slot = tl.maximum((length - 1) // CACHE_BLOCK_SIZE, 0)
        table_addr = tl.load(table_ptrs + group)
        table = table_addr.to(tl.pointer_type(tl.int32))
        source = table + row.to(tl.int64) * table_stride + first_slot
        destination = output + (group * MAX_REQS + row) * STATE_SLOTS
        for slot in tl.static_range(STATE_SLOTS):
            value = tl.load(source + slot)
            tl.store(destination + slot, value)


def launch_get_aligned_state_indices_multi_group_kernel(
    block_table_ptrs_ptr: torch.Tensor,
    seq_lens_ptr: torch.Tensor,
    state_indices_ptr: torch.Tensor,
    block_table_stride_req: int,
    seq_lens_stride: int,
    state_indices_stride_0: int,
    state_indices_stride_1: int,
    state_indices_stride_2: int,
    num_requests: int,
    CACHE_BLOCK_SIZE: int,
    NUM_GROUPS: int,
    BLOCK_GROUPS: int,
    NUM_STATE_SLOTS: int,
    BLOCK_STATE_SLOTS: int,
    BLOCK_ROWS: int,
    **launch_options,
) -> None:
    """Launch the Ascend gather with one program per (request, group)."""
    output = state_indices_ptr
    table_ptrs = block_table_ptrs_ptr
    assert output.ndim == 3 and output.dtype == torch.int32 and output.is_contiguous()
    num_groups, max_reqs, state_slots = output.shape
    assert num_groups == NUM_GROUPS
    assert num_groups > 0 and state_slots > 0 and CACHE_BLOCK_SIZE > 0
    assert 0 <= num_requests <= min(max_reqs, seq_lens_ptr.shape[0])
    assert state_slots <= block_table_stride_req
    assert seq_lens_ptr.ndim == 1 and seq_lens_ptr.dtype in (torch.int32, torch.int64)
    assert (
        table_ptrs.ndim == 1
        and table_ptrs.shape[0] == num_groups
        and table_ptrs.dtype == torch.int64
        and table_ptrs.is_contiguous()
    )
    assert table_ptrs.device == seq_lens_ptr.device == output.device
    if num_requests == 0:
        return
    _aligned_indices_kernel[(num_requests, num_groups)](
        table_ptrs,
        seq_lens_ptr,
        output,
        block_table_stride_req,
        seq_lens_stride,
        num_requests,
        MAX_REQS=max_reqs,
        STATE_SLOTS=state_slots,
        CACHE_BLOCK_SIZE=CACHE_BLOCK_SIZE,
        multibuffer=False,
        unit_flag=False,
    )
