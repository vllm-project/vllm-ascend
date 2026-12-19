# SPDX-License-Identifier: Apache-2.0
"""INT8 Step5 summaries and their scales share the managed KV page."""

from dataclasses import dataclass

import torch

SUMMARY_DIM = 256
# Independent summary writers must not share a 32-byte DMA store block.
# A scale occupies one FP16 lane of its own block; the remaining lanes are
# reserved padding. Data and scales therefore share page lifetime/transfer.
SCALE_STORAGE_BYTES = 32
SCALE_FP16_LANES = SCALE_STORAGE_BYTES // torch.float16.itemsize
INT8_SUMMARY_ROW_BYTES = SUMMARY_DIM + SCALE_STORAGE_BYTES


@dataclass
class Int8Step5SummaryCache:
    mean: torch.Tensor
    scale: torch.Tensor


def bind_int8_summary_cache(cache: torch.Tensor) -> Int8Step5SummaryCache:
    """View managed [pages, 1, regions, 288] bytes without another allocation.

    Every row contains 256 signed INT8 values followed by 32 scale bytes.
    Only the first FP16 scale lane is consumed. No initialized values are
    assumed for regions which have not closed yet.
    """
    if cache.dtype != torch.uint8:
        raise TypeError("INT8 Step5 summary pages must use uint8 backing storage.")
    if cache.ndim != 4 or cache.shape[1] != 1 or cache.shape[-1] != INT8_SUMMARY_ROW_BYTES:
        raise ValueError(f"INT8 Step5 summary pages must have shape [pages, 1, regions, {INT8_SUMMARY_ROW_BYTES}].")
    if cache.stride(-1) != 1 or cache.stride(-2) != INT8_SUMMARY_ROW_BYTES:
        raise ValueError("INT8 summary rows must be contiguous within each managed page.")
    if cache.stride(0) < cache.shape[2] * INT8_SUMMARY_ROW_BYTES:
        raise ValueError("INT8 summary pages must not overlap.")
    if cache.stride(0) % SCALE_STORAGE_BYTES or cache.data_ptr() % SCALE_STORAGE_BYTES:
        raise ValueError(f"INT8 summary pages must be aligned to {SCALE_STORAGE_BYTES}-byte store blocks.")
    rows = cache[:, 0]
    mean = rows[..., :SUMMARY_DIM].view(torch.int8)
    scale = rows[..., SUMMARY_DIM:].view(torch.float16)[..., :1]
    return Int8Step5SummaryCache(mean, scale)
