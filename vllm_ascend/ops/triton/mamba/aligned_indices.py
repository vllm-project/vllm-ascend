# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Gather each Mamba group's physical state indices into its persistent output."""

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.v1.worker.mamba_utils import MambaSpecDecodeGPUContext


def compute_aligned_state_indices(
    self: "MambaSpecDecodeGPUContext", seq_lens: torch.Tensor, num_reqs: int
) -> torch.Tensor:
    """Gather the live rows of every group's state IDs into the context's output."""
    assert self.is_initialized and self.aligned_state_indices is not None
    output = self.aligned_state_indices
    tables = self.aligned_index_block_tables
    cache_block_size = self.block_size
    assert output.ndim == 3 and output.dtype == torch.int32 and output.is_contiguous()
    num_groups, max_reqs, state_slots = output.shape
    assert num_groups > 0 and state_slots > 0 and cache_block_size > 0
    assert len(tables) == num_groups
    assert 0 <= num_reqs <= min(max_reqs, seq_lens.shape[0])
    assert state_slots <= self.block_table_stride_req
    assert seq_lens.ndim == 1 and seq_lens.dtype in (torch.int32, torch.int64)
    for table in tables:
        assert table.ndim == 2 and table.dtype == torch.int32
        assert table.shape[0] >= num_reqs and table.shape[1] >= state_slots
        assert table.device == seq_lens.device == output.device
    if num_reqs == 0:
        return output[:, :0]

    lengths = seq_lens[:num_reqs].to(dtype=torch.int64)
    first_slot = torch.clamp((lengths - 1) // cache_block_size, min=0)
    columns = first_slot[:, None] + torch.arange(state_slots, device=output.device, dtype=torch.int64)[None, :]
    for group, table in enumerate(tables):
        # Write directly into the persistent destination. Besides avoiding a
        # temporary gather result and a second copy, this uses only native
        # tensor indexing, not the indirect pointer arithmetic that
        # TritonToUnstructure cannot lower on Ascend.
        torch.gather(table[:num_reqs], 1, columns, out=output[group, :num_reqs])
    return output[:, :num_reqs]
