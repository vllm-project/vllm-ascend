"""Select the CANN v8 whole-query schedule without changing sparse indices or the model's arithmetic."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _whole_rows(header):
    i = tl.arange(0, 16)
    known = (
        (tl.load(header) == 0x5341534D) & (tl.load(header + 1) == 8) & (tl.load(header + 2) == 272)
    )
    flags = tl.load(header + 8)
    # Under v8, the non-FD schedule uses the original SA task count at index 4.
    # The regular kernel distributes those complete queries across the physical cores.
    use = known & (flags == 3)
    tl.store(header + i, tl.where(i == 8, 2, 0), mask=use & (i >= 5) & (i <= 10))


def whole_rows(metadata):
    if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.numel() != 1024:
        raise ValueError("Expected Ascend 950 GBSA v8 int32[1024] metadata")
    _whole_rows[(1,)](metadata)
    return metadata
