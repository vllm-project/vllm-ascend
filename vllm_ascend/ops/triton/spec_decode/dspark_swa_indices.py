# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2


@triton.jit(do_not_specialize=["num_reqs", "index_width"])
def _build_dspark_swa_indices_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    indices_ptr,
    lengths_ptr,
    num_reqs,
    index_width,
    Q_STRIDE: tl.constexpr,
    SEQ_STRIDE: tl.constexpr,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    token_idx = tl.program_id(0)
    col_block = tl.program_id(1)

    req_offsets = tl.arange(0, BLOCK_REQS)
    req_ends = tl.load(
        query_start_loc_ptr + (req_offsets + 1) * Q_STRIDE,
        mask=req_offsets < num_reqs,
        other=0x7FFFFFFF,
    )
    req_idx = tl.sum((token_idx >= req_ends).to(tl.int32), axis=0)

    valid_req = req_idx < num_reqs
    query_start = tl.load(query_start_loc_ptr + req_idx * Q_STRIDE, mask=valid_req, other=0)
    query_end = tl.load(query_start_loc_ptr + (req_idx + 1) * Q_STRIDE, mask=valid_req, other=0)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + req_idx * SEQ_STRIDE, mask=valid_req, other=0)
    prefix_len = seq_len - query_len
    start_pos = tl.maximum(prefix_len - WINDOW_SIZE, 0)
    visible_len = seq_len - start_pos

    cols = col_block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    valid_col = cols < index_width
    slot = tl.where(cols < visible_len, start_pos + cols, -1)
    tl.store(indices_ptr + token_idx * index_width + cols, slot, mask=valid_col)
    tl.store(lengths_ptr + token_idx, visible_len, mask=col_block == 0)


def build_dspark_swa_indices_triton(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    num_tokens: int,
    index_width: int,
    window_size: int,
    *,
    indices_output: torch.Tensor | None = None,
    lengths_output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build request-local DSpark SWA indices with one kernel launch."""
    device = query_start_loc.device

    def _output_buffer(out: torch.Tensor | None, shape: tuple[int, ...]) -> torch.Tensor:
        if out is None:
            return torch.empty(shape, dtype=torch.int32, device=device)
        if out.shape != shape or out.dtype != torch.int32 or out.device != device or not out.is_contiguous():
            raise ValueError(f"DSpark output must be contiguous int32 on {device} with shape {shape}")
        return out

    indices = _output_buffer(indices_output, (num_tokens, 1, index_width))
    lengths = _output_buffer(lengths_output, (num_tokens, 1))
    if num_tokens == 0:
        return indices, lengths

    num_reqs = seq_lens.shape[0]
    block_reqs = next_power_of_2(max(1, num_reqs))
    block_cols = next_power_of_2(index_width)
    grid = (num_tokens, (index_width + block_cols - 1) // block_cols)
    _build_dspark_swa_indices_kernel[grid](
        query_start_loc,
        seq_lens,
        indices,
        lengths,
        num_reqs,
        index_width,
        Q_STRIDE=query_start_loc.stride(0),
        SEQ_STRIDE=seq_lens.stride(0),
        WINDOW_SIZE=window_size,
        BLOCK_REQS=block_reqs,
        BLOCK_COLS=block_cols,
    )
    return indices, lengths
