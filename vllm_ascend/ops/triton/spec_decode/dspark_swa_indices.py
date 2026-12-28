# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _build_dspark_swa_indices_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    indices_ptr,
    lengths_ptr,
    num_reqs,
    index_width,
    WINDOW_SIZE: tl.constexpr,
    BLOCK_REQS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    token_idx = tl.program_id(0)
    col_block = tl.program_id(1)

    req_offsets = tl.arange(0, BLOCK_REQS)
    req_ends = tl.load(
        query_start_loc_ptr + req_offsets + 1,
        mask=req_offsets < num_reqs,
        other=0x7FFFFFFF,
    )
    req_idx = tl.sum((token_idx >= req_ends).to(tl.int32), axis=0)

    valid_req = req_idx < num_reqs
    query_start = tl.load(query_start_loc_ptr + req_idx, mask=valid_req, other=0)
    query_end = tl.load(query_start_loc_ptr + req_idx + 1, mask=valid_req, other=0)
    query_len = query_end - query_start
    seq_len = tl.load(seq_lens_ptr + req_idx, mask=valid_req, other=0)
    prefix_len = seq_len - query_len
    start_pos = tl.maximum(prefix_len - WINDOW_SIZE, 0)
    visible_len = seq_len - start_pos

    cols = col_block * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    valid_col = cols < index_width
    slot = tl.where(cols < visible_len, start_pos + cols, -1)
    tl.store(indices_ptr + token_idx * index_width + cols, slot, mask=valid_col)
    tl.store(lengths_ptr + token_idx, visible_len, mask=col_block == 0)


def _resolve_output_buffer(
    output: torch.Tensor | None,
    expected_shape: tuple[int, ...],
    device: torch.device,
    name: str,
) -> torch.Tensor:
    if output is None:
        return torch.empty(expected_shape, dtype=torch.int32, device=device)
    if (
        tuple(output.shape) != expected_shape
        or output.dtype != torch.int32
        or output.device != device
        or not output.is_contiguous()
    ):
        raise ValueError(
            f"{name} must be contiguous INT32{expected_shape} on {device}, "
            f"got {output.dtype}{tuple(output.shape)} on {output.device} (contiguous={output.is_contiguous()})"
        )
    return output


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
    """Build request-local DSpark SWA indices with one kernel launch.

    When ``indices_output`` and/or ``lengths_output`` are provided, the kernel
    writes into them in place and returns them without allocating fresh
    output buffers.
    """
    if num_tokens < 0:
        raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
    if index_width <= 0:
        raise ValueError(f"index_width must be positive, got {index_width}")
    if window_size < 0:
        raise ValueError(f"window_size must be non-negative, got {window_size}")

    device = query_start_loc.device
    indices = _resolve_output_buffer(indices_output, (num_tokens, 1, index_width), device, "indices_output")
    lengths = _resolve_output_buffer(lengths_output, (num_tokens, 1), device, "lengths_output")
    if num_tokens == 0:
        return indices, lengths

    num_reqs = seq_lens.shape[0]
    block_reqs = triton.next_power_of_2(max(1, num_reqs))
    block_cols = triton.next_power_of_2(index_width)
    grid = (num_tokens, triton.cdiv(index_width, block_cols))
    _build_dspark_swa_indices_kernel[grid](
        query_start_loc,
        seq_lens,
        indices,
        lengths,
        num_reqs,
        index_width,
        WINDOW_SIZE=window_size,
        BLOCK_REQS=block_reqs,
        BLOCK_COLS=block_cols,
    )
    return indices, lengths
