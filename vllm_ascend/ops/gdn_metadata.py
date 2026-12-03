# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Torch-only chunk metadata shared with the native 310P GDN builder."""

import torch


def _chunk_counts(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    return (cu_seqlens[1:] - cu_seqlens[:-1] + chunk_size - 1) // chunk_size


def prepare_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    counts = _chunk_counts(cu_seqlens, chunk_size).tolist()
    if not counts:
        return cu_seqlens.new_empty((0, 2))
    indices = torch.cat([torch.arange(n) for n in counts])
    return torch.stack([indices.eq(0).cumsum(0) - 1, indices], 1).to(cu_seqlens)


def prepare_final_chunk_indices(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    return (_chunk_counts(cu_seqlens, chunk_size) + 1).cumsum(0) - 1


def prepare_chunk_offsets(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    return torch.cat([cu_seqlens.new_zeros(1), _chunk_counts(cu_seqlens, chunk_size)]).cumsum(-1)


def prepare_update_chunk_offsets(cu_seqlens: torch.Tensor, chunk_size: int) -> torch.Tensor:
    return torch.cat([cu_seqlens.new_zeros(1), _chunk_counts(cu_seqlens, chunk_size) + 1]).cumsum(-1)
