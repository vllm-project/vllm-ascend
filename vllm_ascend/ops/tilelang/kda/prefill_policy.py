# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side sequence bounds and VK cache layout for paged KDA."""

from itertools import pairwise
from typing import NamedTuple

import torch

KDA_PREFILL_HEAD_DIM = 128


class KdaPrefillOffsets(NamedTuple):
    starts: tuple[int, ...]
    max_length: int


def prepare_kda_prefill_offsets(starts: tuple[int, ...] | None) -> KdaPrefillOffsets | None:
    if starts is None or len(starts) < 2 or starts[0] != 0:
        return None
    longest = 0
    for start, end in pairwise(starts):
        length = end - start
        if length <= 0:
            return None
        longest = max(longest, length)
    return KdaPrefillOffsets(starts, longest)


def has_kda_prefill_vectors(offsets, slots, flags, count, device) -> bool:
    return all(
        isinstance(t, torch.Tensor)
        and t.device == device
        and t.dtype == dtype
        and t.shape == (size,)
        and t.is_contiguous()
        for t, dtype, size in (
            (offsets, torch.int32, count + 1),
            (slots, torch.int32, count),
            (flags, torch.bool, count),
        )
    )


def has_kda_prefill_state_rows(state, heads, head_dim) -> bool:
    return state.shape[1:] == (heads, head_dim, head_dim) and state.stride()[1:] == (head_dim * head_dim, head_dim, 1)


def resolve_kda_prefill_offsets(tokens, heads, head_dim, cu_seqlens_host) -> KdaPrefillOffsets | None:
    """Reuse validated offsets or prepare them for a standalone call."""
    if head_dim != KDA_PREFILL_HEAD_DIM or heads <= 0:
        return None
    offsets = (
        cu_seqlens_host
        if isinstance(cu_seqlens_host, KdaPrefillOffsets)
        else prepare_kda_prefill_offsets(cu_seqlens_host)
    )
    return offsets if offsets is not None and offsets.starts[-1] == tokens else None
