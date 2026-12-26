# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit cache-writer ownership for mixed attention batches.

A mixed batch may contain a compact token subset whose KV rows are written by a
fused operator (for example fused QKV/RoPE/cache), while the remaining rows stay
owned by the attention backend. ``CacheWriterOwnership`` records that split once
when the metadata is built, and the canonical backend writer only writes the
rows it owns so every target KV row has exactly one writer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch


def validate_fused_token_subset(num_tokens: int, fused_token_indices: Sequence[int]) -> tuple[int, ...]:
    """Validate the compact token subset owned by a fused operator.

    Indices must be strictly increasing within ``[0, num_tokens)`` so each KV
    row has exactly one writer and the subset stays compact for graph replay.
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    fused = tuple(int(index) for index in fused_token_indices)
    previous = -1
    for index in fused:
        if index < 0 or index >= num_tokens:
            raise ValueError(f"fused token index {index} is out of range [0, {num_tokens})")
        if index <= previous:
            raise ValueError(f"fused token indices must be strictly increasing without duplicates, got {fused}")
        previous = index
    return fused


@dataclass(frozen=True)
class CacheWriterOwnership:
    """Exactly-one-writer split of KV rows for a mixed attention batch.

    ``fused_token_indices`` selects the compact token subset written by a fused
    operator; ``backend_token_indices`` is the complement written by the
    attention backend. Both are 1-D int64 device tensors built once per step so
    the write path needs no host synchronization.
    """

    num_tokens: int
    fused_token_indices: torch.Tensor
    backend_token_indices: torch.Tensor

    @property
    def num_backend_tokens(self) -> int:
        return int(self.backend_token_indices.numel())

    @classmethod
    def from_fused_indices(
        cls,
        num_tokens: int,
        fused_token_indices: Sequence[int],
        device: torch.device | str,
    ) -> CacheWriterOwnership:
        fused = validate_fused_token_subset(num_tokens, fused_token_indices)
        fused_cpu = torch.tensor(fused, dtype=torch.long, device="cpu")
        mask = torch.ones(num_tokens, dtype=torch.bool, device="cpu")
        mask[fused_cpu] = False
        backend_cpu = torch.arange(num_tokens, dtype=torch.long, device="cpu")[mask]
        return cls(
            num_tokens=num_tokens,
            fused_token_indices=fused_cpu.to(device=device),
            backend_token_indices=backend_cpu.to(device=device),
        )


def select_backend_cache_inputs(
    ownership: CacheWriterOwnership,
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the ``(key, value, slot_mapping)`` rows owned by the backend."""
    indices = ownership.backend_token_indices.to(device=slot_mapping.device)
    return (
        key.index_select(0, indices),
        value.index_select(0, indices),
        slot_mapping.index_select(0, indices),
    )
