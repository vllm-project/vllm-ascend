# SPDX-License-Identifier: Apache-2.0
"""Prepare visible token ranges for padded decode batches on device."""

from vllm.triton_utils import tl, triton


@triton.jit
def _compressed_bounds(SEQ, TOKEN_SLOTS, STARTS, ENDS):
    row = tl.program_id(0)
    valid = tl.load(TOKEN_SLOTS + row) >= 0
    tl.store(STARTS + row, 0)
    tl.store(ENDS + row, tl.where(valid, tl.maximum(tl.load(SEQ + row), 0), 0))


def compute_decode_bounds(seq_lens, slots, starts, ends):
    """Exclude padded rows before compressed decode."""
    _compressed_bounds[(starts.numel(),)](seq_lens, slots, starts, ends)
