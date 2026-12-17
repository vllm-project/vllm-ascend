# SPDX-License-Identifier: Apache-2.0
"""Prepare decode bounds and MTP verification queries on device."""

from vllm.triton_utils import tl, triton


@triton.jit
def _compressed_bounds(SEQ, TOKEN_SLOTS, STARTS, ENDS):
    row = tl.program_id(0)
    valid = tl.load(TOKEN_SLOTS + row) >= 0
    tl.store(STARTS + row, 0)
    tl.store(ENDS + row, tl.where(valid, tl.maximum(tl.load(SEQ + row), 0), 0))


@triton.jit
def _prepare_verification(
    QUERY,
    SEQ,
    SLOTS,
    FP32_QUERY,
    STARTS,
    ENDS,
    QUERY_ENDS,
    BATCH: tl.constexpr,
    HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
    DIM: tl.constexpr,
):
    request, token, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    channels = tl.arange(0, DIM)
    for group in range(GROUPS):
        source = ((((request * WIDTH + token) * HEADS + head) * GROUPS) + group) * DIM + channels
        target = ((((head * BATCH + request) * WIDTH + token) * GROUPS) + group) * DIM + channels
        tl.store(FP32_QUERY + target, tl.load(QUERY + source).to(tl.float32))
    if (token == 0) & (head == 0):
        row = tl.arange(0, TILE)
        position = row // GROUPS
        length = tl.load(SEQ + request)
        slot = tl.load(SLOTS + request * WIDTH + position, position < WIDTH, other=-1)
        end = tl.where(slot >= 0, tl.maximum(length - (WIDTH - 1 - position), 0), 0)
        tl.store(STARTS + request, 0)
        tl.store(ENDS + request, tl.max(end, 0))
        tl.store(QUERY_ENDS + request * TILE + row, end)


def compute_decode_bounds(seq_lens, slots, starts, ends):
    """Exclude padded rows before compressed decode."""
    _compressed_bounds[(starts.numel(),)](seq_lens, slots, starts, ends)


def prepare_verification(query, seq_lens, slots, fp32_query, starts, ends, row_ends, query_len):
    """Pack verification queries and set a causal upper bound for each row."""
    heads, batch, groups, dim = fp32_query.shape
    query_groups = groups // query_len
    tile = row_ends.shape[-1]
    _prepare_verification[(batch, query_len, heads)](
        query,
        seq_lens,
        slots,
        fp32_query,
        starts,
        ends,
        row_ends,
        batch,
        heads,
        query_len,
        query_groups,
        tile,
        dim,
        compile_mode="simd",
        num_stages=1,
        enable_auto_bind_sub_block=False,
    )
