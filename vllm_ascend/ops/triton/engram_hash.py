# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engram hash kernels; model code owns buffers and launch scheduling."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_tokens", "num_query_rows"])
def _engram_req_index_kernel(
    query_start_loc,
    req_ids,
    num_tokens,
    num_query_rows,
    query_stride,
    BLOCK_T: tl.constexpr,
):
    """Map each token to the request row whose chunk contains it.

    TODO(#29391): Fold the search back into the hash once bishengir can compile both.
    Split out of ``_hash_ids_kernel``: the Ascend bishengir backend aborts on
    the per-token search when it shares a kernel with the hash body
    ("LLVM ERROR: The buffer memory has been released"), while both halves
    compile on their own. Hoisting also runs the search once per token instead
    of once per (token, layer) program.
    """
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = token < num_tokens
    lo = tl.full((BLOCK_T,), 0, tl.int32)
    hi = tl.full((BLOCK_T,), num_query_rows, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc + (mid + 1) * query_stride, lo < hi, other=0)
        right = token >= end
        active = lo < hi
        lo = tl.where(active & right, mid + 1, lo)
        hi = tl.where(active & ~right, mid, hi)
    tl.store(req_ids + token, tl.minimum(lo, num_query_rows - 1), mask=valid)


@triton.jit(do_not_specialize=["num_tokens"])
def _hash_ids_kernel(
    input_ids,
    token_map,
    dead_mask,
    positions,
    query_start_loc,
    req_ids,
    multipliers,
    primes,
    offsets,
    lookback_token_ids,
    lookback_dead_mask,
    output,
    num_tokens,
    pad_id,
    input_stride,
    mask_stride,
    position_stride,
    query_stride,
    MAX_NGRAM: tl.constexpr,
    num_heads,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    dead_id,
    lookback_depth,
    lookback_row_stride,
    lookback_col_stride,
    lookback_mask_row_stride,
    lookback_mask_col_stride,
    is_padding_ptr=None,
    mask_out=None,
    IMAGE_TOKEN_ID: tl.constexpr = -1,
    FUSED_DEAD_MASK: tl.constexpr = False,
    HAS_PADDING: tl.constexpr = False,
    WRITE_MASK: tl.constexpr = False,
    BLOCKED_MASK: tl.constexpr = False,
    LAYER_FIRST: tl.constexpr = False,
):
    token = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    layer = tl.program_id(1)
    num_layers = tl.num_programs(1)
    valid = token < num_tokens
    if HAS_PADDING:
        token_valid = valid & ~tl.load(is_padding_ptr + token, valid, other=True).to(tl.int1)
    else:
        token_valid = valid
    # The request search lives in _engram_req_index_kernel (see its docstring).
    req = tl.load(req_ids + token, valid, other=0).to(tl.int64)
    chunk_idx = tl.load(query_start_loc + req * query_stride)
    chunk_idx = tl.minimum(chunk_idx, num_tokens - 1).to(tl.int64)
    chunk_start = tl.load(positions + chunk_idx * position_stride)
    position = tl.load(positions + token * position_stride, valid, other=0).to(tl.int64)
    head = tl.arange(0, BLOCK_H)
    blocked = ~token_valid
    rolling = tl.full((BLOCK_T,), 0, tl.int64)
    for shift in tl.static_range(MAX_NGRAM):
        lookback = position - shift
        in_batch = lookback >= chunk_start
        batch_idx = tl.maximum(token - shift, 0)
        batch_token = tl.load(input_ids + batch_idx * input_stride, token_valid & in_batch, other=0)
        if FUSED_DEAD_MASK:
            batch_dead = batch_token == IMAGE_TOKEN_ID
        else:
            batch_dead = tl.load(dead_mask + batch_idx * mask_stride, valid & in_batch, other=False).to(tl.int1)
        live = token_valid & in_batch & ~batch_dead
        # Triton-Ascend can miscompile both token_map gathers if live also selects the address.
        batch_source = tl.load(token_map + tl.where(batch_dead, 0, batch_token), live, other=dead_id)
        if WRITE_MASK and shift == 0:
            if layer == 0:
                active = token_valid & ~batch_dead
                tl.store(mask_out + token, ~active if BLOCKED_MASK else active, mask=valid)

        col = chunk_start - 1 - lookback
        in_window = token_valid & ~in_batch & (col >= 0) & (col < lookback_depth)
        col = tl.minimum(tl.maximum(col, 0), lookback_depth - 1)
        # Both indices are bounded. Apply in_window after loading to avoid incorrect sparse gathers on A3.
        window_token = tl.load(
            lookback_token_ids + req * lookback_row_stride + col * lookback_col_stride,
            valid,
            other=-1,
        )
        known = in_window & (window_token >= 0)
        if FUSED_DEAD_MASK:
            window_dead = window_token == IMAGE_TOKEN_ID
        else:
            window_dead = tl.load(
                lookback_dead_mask + req * lookback_mask_row_stride + col * lookback_mask_col_stride,
                valid,
                other=False,
            ).to(tl.int1)
        live = known & ~window_dead
        window_source = tl.load(token_map + tl.where(window_dead, 0, tl.maximum(window_token, 0)), live, other=dead_id)

        source = tl.where(in_batch, batch_source, tl.where(known, window_source, pad_id)).to(tl.int64)
        blocked |= (lookback < 0) | (source == dead_id)
        value = tl.where(blocked, pad_id, source)
        multiplier = tl.load(multipliers + layer * MAX_NGRAM + shift)
        rolling ^= value * multiplier
        if shift > 0:
            col = (shift - 1) * num_heads + head
            param_offset = layer * (MAX_NGRAM - 1) * num_heads + col
            prime = tl.load(primes + param_offset, head < num_heads, other=1)
            offset = tl.load(offsets + param_offset, head < num_heads, other=0)
            hashed = rolling[:, None] % prime[None, :] + offset[None, :]
            if LAYER_FIRST:
                out_offset = (layer * num_tokens + token.to(tl.int64))[:, None] * ((MAX_NGRAM - 1) * num_heads) + col[
                    None, :
                ]
            else:
                out_offset = (token.to(tl.int64) * num_layers + layer)[:, None] * ((MAX_NGRAM - 1) * num_heads) + col[
                    None, :
                ]
            tl.store(output + out_offset, hashed, valid[:, None] & (head < num_heads))
