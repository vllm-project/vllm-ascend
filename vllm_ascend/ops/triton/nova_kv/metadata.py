# SPDX-License-Identifier: Apache-2.0
"""Prepare visible token ranges for padded decode batches on device."""

from vllm.triton_utils import tl, triton


@triton.jit
def _compressed_bounds(SEQ, TOKEN_SLOTS, STARTS, ENDS, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    valid = tl.load(TOKEN_SLOTS + row) >= 0
    tl.store(STARTS + row, 0)
    # The draft tokens have already been stored. Each query may see only
    # the prefix through its own position, including across page boundaries.
    end = tl.load(SEQ + row // WIDTH) - (WIDTH - 1 - row % WIDTH)
    tl.store(ENDS + row, tl.where(valid, tl.maximum(end, 0), 0))


def compute_decode_bounds(seq_lens, slots, starts, ends, width: int = 1):
    """Exclude padded rows before compressed decode."""
    if (
        width < 1
        or seq_lens.numel() * width != slots.numel()
        or starts.shape != slots.shape
        or ends.shape != slots.shape
    ):
        raise ValueError("NOVA-KV verification requires one slot per query")
    _compressed_bounds[(starts.numel(),)](seq_lens, slots, starts, ends, width)
