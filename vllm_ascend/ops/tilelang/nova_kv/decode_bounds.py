# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side bounds for ordinary decode and fixed-width verification."""

import torch

from ._jit import launch


def _validate_bounds(seq_lens, slots, starts, ends, width):
    if (
        width < 1
        or seq_lens.ndim != 1
        or slots.ndim != 1
        or seq_lens.numel() * width != slots.numel()
        or starts.shape != slots.shape
        or ends.shape != slots.shape
    ):
        raise ValueError("NOVA-KV verification requires one slot per query")
    if (
        seq_lens.dtype not in (torch.int32, torch.int64)
        or slots.dtype not in (torch.int32, torch.int64)
        or starts.dtype != torch.int32
        or ends.dtype != torch.int32
        or any(t.device != slots.device or not t.is_contiguous() for t in (seq_lens, slots, starts, ends))
    ):
        raise ValueError("NOVA-KV decode requires contiguous integer metadata and INT32 bounds on one device")


def compute_decode_bounds(seq_lens, slots, starts, ends, width: int = 1, *, slot_capacity: int):
    """Only expose history for slots accepted by the paged writer."""
    _validate_bounds(seq_lens, slots, starts, ends, width)
    if slots.numel():
        key = (width, str(seq_lens.dtype).split(".")[-1], str(slots.dtype).split(".")[-1], slot_capacity)
        launch("causal_bounds", "build_bounds", key, (seq_lens, slots, starts, ends))
