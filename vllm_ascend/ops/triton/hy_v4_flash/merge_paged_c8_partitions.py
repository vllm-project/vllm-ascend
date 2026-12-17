# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HY4 DFly merge paged c8 partitions."""

import torch
from vllm.triton_utils import tl, triton

# Eight heads times the 512-wide MLA latent per merge program.
_MERGE_ROWS_PER_PROGRAM = 8


@triton.jit(do_not_specialize=["num_queries"])
def _merge_attention_partitions_kernel(
    context_ptr,
    maximum_ptr,
    sums_ptr,
    partition_live_ptr,
    sinks_ptr,
    output_ptr,
    num_queries,
    NUM_HEADS: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, VALUE_DIM)
    num_rows = num_queries * NUM_HEADS
    valid = row < num_rows
    # QSFA returns all history queries followed by all local queries.
    query = row // NUM_HEADS
    h_live = tl.load(partition_live_ptr + query, valid, 0).to(tl.int1)
    l_live = tl.load(partition_live_ptr + num_queries + query, valid, 0).to(tl.int1)
    h_max = tl.load(maximum_ptr + row, h_live, -float("inf"))
    l_max = tl.load(maximum_ptr + num_rows + row, l_live, -float("inf"))
    h_sum = tl.load(sums_ptr + row, h_live, 0.0)
    l_sum = tl.load(sums_ptr + num_rows + row, l_live, 0.0)
    inf = float("inf")
    # QSFA can report empty statistics even when metadata marks a partition live.
    h_live = h_live & (h_sum > 0.0) & (h_sum < inf) & (h_max > -inf) & (h_max < inf)
    l_live = l_live & (l_sum > 0.0) & (l_sum < inf) & (l_max > -inf) & (l_max < inf)
    h_max = tl.where(h_live, h_max, -inf)
    l_max = tl.where(l_live, l_max, -inf)
    sink = tl.load(sinks_ptr + row % NUM_HEADS, valid, -inf)
    peak = tl.maximum(tl.maximum(h_max, l_max), sink)
    finite_peak = (peak > -inf) & (peak < inf)
    safe_peak = tl.where(finite_peak, peak, 0.0)
    h_live = h_live & finite_peak
    l_live = l_live & finite_peak
    h_weight = tl.where(h_live, h_sum, 0.0) * tl.exp(tl.where(h_live, h_max, -inf) - safe_peak)
    l_weight = tl.where(l_live, l_sum, 0.0) * tl.exp(tl.where(l_live, l_max, -inf) - safe_peak)
    total = h_weight + l_weight + tl.exp(tl.where(finite_peak, sink, -inf) - safe_peak)
    safe_total = tl.where(total > 0.0, total, 1.0)
    index = row[:, None] * VALUE_DIM + col[None, :]
    history_values = tl.load(context_ptr + index, h_live[:, None], 0.0).to(tl.float32)
    local_values = tl.load(context_ptr + num_rows * VALUE_DIM + index, l_live[:, None], 0.0).to(tl.float32)
    value = (history_values * h_weight[:, None] + local_values * l_weight[:, None]) / safe_total[:, None]
    tl.store(output_ptr + index, value, valid[:, None])


def merge_paged_c8_partitions(
    context: torch.Tensor,
    maximum: torch.Tensor,
    sums: torch.Tensor,
    partition_live: torch.Tensor,
    sinks: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Merge contiguous QSFA history and local outputs and apply the sink once.

    Context has shape [2 * queries, heads, value_dim] with an optional singleton
    query axis after the leading dimension. Max/sum contain FP32 statistics
    with the same query/head order. Return [queries, heads, value_dim] in the
    context dtype (FP16/BF16/FP32), with zeros where both partitions are empty.
    Statistics/sinks are FP32 and partition_live is bool; all inputs must be
    contiguous on one device and remain read-only. A supplied output slice
    must be contiguous and is overwritten in place.
    """
    partition_rows, heads, value_dim = context.shape[0], context.shape[-2], context.shape[-1]
    # The QSFA ABI supplies contiguous FP32 statistics on the context device.
    if not partition_rows or partition_rows % 2 or not heads or not value_dim or (value_dim & (value_dim - 1)):
        raise ValueError("Paged C8 merge requires complete partition pairs and a power-of-two value dimension")
    num_queries = partition_rows // 2
    shape = (num_queries, heads, value_dim)
    if out is None:
        out = context.new_empty(shape)
    elif out.shape != shape or out.dtype != context.dtype or out.device != context.device or not out.is_contiguous():
        raise ValueError("Paged C8 output must match the contiguous context slice")
    _merge_attention_partitions_kernel[(triton.cdiv(num_queries * heads, _MERGE_ROWS_PER_PROGRAM),)](
        context,
        maximum,
        sums,
        partition_live,
        sinks,
        out,
        num_queries,
        NUM_HEADS=heads,
        VALUE_DIM=value_dim,
        BLOCK_ROWS=_MERGE_ROWS_PER_PROGRAM,
    )
    return out
