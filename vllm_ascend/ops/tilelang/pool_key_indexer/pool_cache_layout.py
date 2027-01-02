# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from math import lcm

import torch

NUM_HEADS = 32
HEAD_DIM = 128
POOL_SIZE = 4
TOKEN_TOPK = 2048
OUTPUT_WIDTH = TOKEN_TOPK + POOL_SIZE - 1
SCORE_TILE_WIDTH = 128
SCORE_CORES = 32
MAX_SCORE_ROWS = 8
VECTOR_CORES = 64
SHORT_POOL_CAPACITY = 4096
_RESIDENT_POOL_CAPACITY = 33280
_SELECT_RUN = TOKEN_TOPK // POOL_SIZE
# Each worker needs a full first sort run even just above the short-row cutoff.
_MAX_SELECT_SPLITS = SHORT_POOL_CAPACITY // _SELECT_RUN
# A two-way scan does not amortize the extra launch and serial merge.
_MIN_SELECT_SPLITS = 4
_PARTIAL_RUN_WORDS = 2 * _SELECT_RUN  # FP32 scores and int32 IDs


def pool_selection_plan(rows: int, capacity: int) -> tuple[int, bool]:
    """Return the partitions per row and whether to use a whole-row histogram."""
    if capacity < SHORT_POOL_CAPACITY:
        return 1, False

    if capacity <= _RESIDENT_POOL_CAPACITY or rows <= 0:
        return 1, True

    # Only work beyond the first resident tile can pay for writing and rereading partials.
    overflow = capacity - _RESIDENT_POOL_CAPACITY
    workers = min(VECTOR_CORES // rows, _MAX_SELECT_SPLITS, overflow // (2 * _PARTIAL_RUN_WORDS))
    if workers < _MIN_SELECT_SPLITS:
        return 1, True
    return 1 << (workers.bit_length() - 1), False


def score_group_rows(tokens: int, requests: int) -> int:
    """Pack whole requests into an even Cube group when the layout allows it."""
    if not requests or not tokens:
        return MAX_SCORE_ROWS
    # The kernel still reads live request boundaries on every replay.
    stride = (tokens + requests - 1) // requests
    alignment = lcm(stride, 2)
    if alignment > MAX_SCORE_ROWS:
        return MAX_SCORE_ROWS
    group = MAX_SCORE_ROWS // alignment * alignment
    # Favor the wider tile unless a narrower, more than half-full tile reduces padding.
    compact = group - alignment
    if compact > group // 2 and (-tokens) % compact < (-tokens) % group:
        return compact
    return group


def supports_pool_cache(key: torch.Tensor, scales: torch.Tensor) -> bool:
    return (
        key.ndim == 4
        and key.shape[1] in (16, 32, 64, 128)
        and key.shape[2:] == (1, HEAD_DIM)
        and key.dtype is torch.float8_e4m3fn
        and key.stride(3) == 1
        and key.stride(1) == HEAD_DIM
        and key.stride(0) >= key.shape[1] * HEAD_DIM
        and scales.device == key.device
        and scales.shape == key.shape[:2]
        and scales.dtype == torch.float32
        and scales.stride(1) == 1
        and scales.stride(0) >= key.shape[1]
    )
