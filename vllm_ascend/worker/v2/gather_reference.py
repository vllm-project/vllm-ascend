# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch block-table gather for the opt-in crash comparison worker."""

import torch


def torch_gather_block_tables(tables, idx_mapping, num_reqs_padded, out=None, out_ptrs=None):
    """Match the Triton gather's valid cells, untouched tails and zero padding.

    Keep the existing output storage: decode graphs can reference its address.
    This reference intentionally uses ordinary tensor operators, not the packed
    device pointer arrays used by the upstream Triton kernel.
    """
    if tables.num_kv_cache_groups == 0:
        return ()
    if out is None:
        out = tuple(tables.input_block_tables)
    else:
        assert out_ptrs is not None
        assert len(out) == tables.num_kv_cache_groups

    num_reqs = idx_mapping.shape[0]
    indices = idx_mapping.to(dtype=torch.long)
    for group, destination in enumerate(out):
        if num_reqs:
            source = tables.block_tables[group].gpu
            rows = torch.index_select(source, 0, indices)
            counts = torch.index_select(tables.num_blocks.gpu[group], 0, indices)
            offsets = torch.arange(source.shape[1], device=source.device)
            valid = offsets.unsqueeze(0) < counts.unsqueeze(1)
            active = destination[:num_reqs]
            active.copy_(torch.where(valid, rows, active))
        destination[num_reqs:num_reqs_padded].zero_()
    return tuple(table[:num_reqs_padded] for table in out)
