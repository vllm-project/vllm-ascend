# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["num_requests"])
def _build_k_work_kernel(
    query_start,
    seq_lens,
    output,
    output_rows,
    query_stride,
    seq_stride,
    row_stride,
    column_stride,
    num_requests,
    ratio: tl.constexpr,
    tile_size: tl.constexpr,
):
    req = tl.arange(0, tile_size)
    work = tl.program_id(0) * tile_size + tl.arange(0, tile_size)
    valid_req = req < num_requests
    start = tl.load(query_start + req * query_stride, valid_req, 0)
    end = tl.load(query_start + (req + 1) * query_stride, valid_req, 0)
    lengths = tl.load(seq_lens + req * seq_stride, valid_req, 0)
    queries = end - start
    previous = lengths - queries
    # Triton integer division truncates towards zero. Match Torch floor_divide.
    last_group = tl.where(lengths < 0, lengths - (ratio - 1), lengths) // ratio
    old_group = tl.where(previous < 0, previous - (ratio - 1), previous) // ratio
    counts = tl.where(valid_req & (queries > 0), tl.maximum(last_group - old_group, 1), 0).to(tl.int32)
    ends = tl.cumsum(counts)
    past = (work[None, :] >= ends[:, None]) & valid_req[:, None]
    request = tl.sum(past.to(tl.int32), axis=0)
    live = request < num_requests
    starts = ends - counts
    work_start = tl.sum(tl.where(req[:, None] == request[None, :], starts[:, None], 0), axis=0)
    offset = output + work * row_stride
    tl.store(offset, tl.where(live, request, -1), work < output_rows)
    tl.store(offset + column_stride, tl.where(live, work - work_start, -1), work < output_rows)


def build_qsa_k_work(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    compress_ratio: int,
) -> None:
    """Map compression work to request/local indices without an AI CPU launch."""
    if out.shape[0] == 0:
        return
    tile_size = 32
    _build_k_work_kernel[(triton.cdiv(out.shape[0], tile_size),)](
        query_start_loc,
        seq_lens,
        out,
        out.shape[0],
        query_start_loc.stride(0),
        seq_lens.stride(0),
        out.stride(0),
        out.stride(1),
        seq_lens.shape[0],
        compress_ratio,
        tile_size,
    )
