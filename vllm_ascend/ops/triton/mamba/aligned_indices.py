# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Gather each Mamba group's physical state indices into its persistent output."""

from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext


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


def compute_aligned_state_indices(
    self: "MambaSpecDecodeGPUContext", seq_lens: torch.Tensor, num_reqs: int
) -> torch.Tensor:
    """Gather the live rows of every group's state IDs into the context's output."""
    assert self.is_initialized and self.aligned_state_indices is not None
    output = self.aligned_state_indices
    # Newer contexts keep batch-ordered gather pointers separate from state-copy pointers.
    table_ptrs = getattr(self, "aligned_index_block_table_ptrs", self.block_table_ptrs)
    table_stride = self.block_table_stride_req
    cache_block_size = self.block_size
    assert output.ndim == 3 and output.dtype == torch.int32 and output.is_contiguous()
    num_groups, max_reqs, state_slots = output.shape
    assert num_groups > 0 and state_slots > 0 and cache_block_size > 0
    assert 0 <= num_reqs <= min(max_reqs, seq_lens.shape[0])
    assert state_slots <= table_stride
    assert seq_lens.ndim == 1 and seq_lens.dtype in (torch.int32, torch.int64)
    assert (
        table_ptrs.ndim == 1
        and table_ptrs.shape[0] == num_groups
        and table_ptrs.dtype == torch.int64
        and table_ptrs.is_contiguous()
    )
    assert table_ptrs.device == seq_lens.device == output.device
    if num_reqs == 0:
        return output[:, :0]
    _aligned_indices_kernel[(num_reqs, num_groups)](
        table_ptrs,
        seq_lens,
        output,
        table_stride,
        seq_lens.stride(0),
        num_reqs,
        MAX_REQS=max_reqs,
        STATE_SLOTS=state_slots,
        CACHE_BLOCK_SIZE=cache_block_size,
        multibuffer=False,
        unit_flag=False,
    )
    return output[:, :num_reqs]
