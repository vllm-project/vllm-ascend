from typing import Any

import torch
from vllm.triton_utils import tl, triton


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_padded_reqs",
        "num_tokens",
        "offset_capacity",
        "context_rows",
    ],
)
def _prepare_ple_inputs_kernel(
    query_offsets,
    idx_mapping,
    seq_lens,
    computed_tokens,
    token_history,
    out_offsets,
    out_context,
    num_reqs,
    num_padded_reqs,
    num_tokens,
    offset_capacity,
    context_rows,
    eos_token_id,
    HISTORY_STRIDE: tl.constexpr,
    HISTORY_ROWS: tl.constexpr,
    HISTORY_WIDTH: tl.constexpr,
    CONTEXT_LEN: tl.constexpr,
    USE_PCP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    first_row = tl.program_id(0) * BLOCK_R
    row = first_row + tl.arange(0, BLOCK_R)
    in_offsets = row < offset_capacity
    in_prefix = (row <= num_padded_reqs) & in_offsets
    # Ascend may validate the address of a masked lane. Keep those addresses
    # inside the allocation and use the mask to preserve the actual writes.
    q_start = tl.load(query_offsets + tl.where(in_prefix, row, 0), mask=in_prefix, other=0)
    tl.store(
        out_offsets + tl.where(in_offsets, row, 0),
        tl.where(in_prefix, q_start, num_tokens),
        mask=in_offsets,
    )

    if first_row < context_rows:
        col = tl.arange(0, BLOCK_H)
        history = tl.full((BLOCK_R, BLOCK_H), eos_token_id, tl.int32)
        # An empty rank can have a zero-length idx_mapping.
        if first_row < num_reqs:
            live = row < num_reqs
            safe_row = tl.where(live, row, 0)
            request = tl.load(idx_mapping + safe_row, mask=live, other=0).to(tl.int64)
            active = live & (request >= 0) & (request < HISTORY_ROWS)
            safe_request = tl.where(active, request, 0)
            if USE_PCP:
                q_end = tl.load(query_offsets + tl.where(live, row + 1, 0), mask=live, other=0)
                length = tl.load(seq_lens + safe_row, mask=live, other=0)
                start = length - (q_end - q_start)
            else:
                start = tl.load(computed_tokens + safe_request, mask=active, other=0)

            history_pos = start[:, None].to(tl.int64) + col[None, :] - CONTEXT_LEN
            valid = active[:, None] & (col[None, :] < CONTEXT_LEN) & (history_pos >= 0) & (history_pos < HISTORY_WIDTH)
            safe_pos = tl.where(valid, history_pos, 0)
            history = tl.load(
                token_history + safe_request[:, None] * HISTORY_STRIDE + safe_pos,
                mask=valid,
                other=eos_token_id,
            )

        in_context = (row[:, None] < context_rows) & (col[None, :] < CONTEXT_LEN)
        destination = row[:, None] * CONTEXT_LEN + col[None, :]
        tl.store(out_context + tl.where(in_context, destination, 0), history, mask=in_context)


def prepare_ple_inputs(
    input_batch: Any,
    req_states: Any,
    ngram_context: torch.Tensor,
    ple_query_start_loc: torch.Tensor,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update the existing PLE buffers and return their model input views."""
    use_pcp = input_batch.pcp is not None and not getattr(input_batch, "is_dummy", False)
    padded_reqs = input_batch.num_reqs_after_padding
    context = ngram_context[:padded_reqs] if use_pcp else ngram_context
    history = req_states.all_token_ids.gpu
    context_rows, context_len = context.shape
    offset_capacity = ple_query_start_loc.numel()

    block_rows = 16
    grid = (triton.cdiv(max(context_rows, offset_capacity), block_rows),)
    _prepare_ple_inputs_kernel[grid](
        input_batch.query_start_loc,
        input_batch.idx_mapping,
        input_batch.seq_lens,
        req_states.num_computed_tokens.gpu,
        history,
        ple_query_start_loc,
        context,
        input_batch.num_reqs,
        padded_reqs,
        input_batch.num_tokens,
        offset_capacity,
        context_rows,
        eos_token_id,
        HISTORY_STRIDE=history.stride(0),
        HISTORY_ROWS=history.shape[0],
        HISTORY_WIDTH=history.shape[1],
        CONTEXT_LEN=context_len,
        USE_PCP=use_pcp,
        BLOCK_R=block_rows,
        BLOCK_H=triton.next_power_of_2(context_len),
        num_warps=1,
    )
    return ple_query_start_loc[: padded_reqs + 1], context
