# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure GLM KPool's per-query DCP block-table copy on one NPU.

Run: python benchmarks/benchmark_kpool_dcp_block_table.py
One row/request represents ordinary decode; six represent one token and five
MTP proposals. Each case reports median NPU graph replay time per invocation
using the indexer benchmark's event timer. Inputs and query-to-request IDs are
prepared outside the timed region. Scoring and the inter-rank candidate exchange
are separate operations and are excluded.
"""

import argparse
import json
from functools import partial

import torch
from prepare_indexer_indices import graph_latency_us

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import get_sfa_dcp_max_local_block_table_cols


def prepare_block_table(table, request_ids, local_pools):
    # Match Glm5NextKPoolIndexerBackend._select_dcp_pools, including padding.
    block_table = table.index_select(0, request_ids.clamp(max=table.shape[0] - 1))
    block_table[:, 0].masked_fill_(local_pools == 0, 0)
    return block_table


def benchmark(context, requests, rows_per_request, args):
    cols = get_sfa_dcp_max_local_block_table_cols(
        context, args.logical_block, args.dcp, args.logical_block // args.kernel_block
    )
    stride = cols * args.row_stride_factor
    table = torch.arange(1, requests * stride + 1, dtype=torch.int32, device="npu").view(requests, stride)[:, :cols]
    rows = torch.arange(requests * rows_per_request, dtype=torch.int64, device=table.device)
    ends = torch.arange(1, requests + 1, dtype=torch.int64, device=table.device) * rows_per_request
    request_ids = torch.searchsorted(ends, rows, right=True)
    # Long-context rows have nonempty local history; only zero/nonzero matters for the sentinel mask.
    local_pools = torch.ones_like(request_ids)
    prepare = partial(prepare_block_table, request_ids=request_ids, local_pools=local_pools)
    expected = table[:, None, :].expand(-1, rows_per_request, -1)
    result = prepare(table)
    torch.testing.assert_close(result.view_as(expected), expected)
    print(
        json.dumps(
            {
                "max_model_len": context,
                "logical_block": args.logical_block,
                "kernel_block": args.kernel_block,
                "dcp": args.dcp,
                "requests": requests,
                "query_rows_per_request": rows_per_request,
                "local_columns": cols,
                "input_row_stride": table.stride(0),
                "source_table_bytes": table.nbytes,
                "expanded_table_bytes": result.nbytes,
                "gather_us": graph_latency_us(lambda t: t.index_select(0, request_ids), table),
                "clamp_gather_and_mask_us": graph_latency_us(prepare, table),
            }
        ),
        flush=True,
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-model-len", type=int, nargs="+", default=[131072, 1048576])
    parser.add_argument("--requests", type=int, nargs="+", default=[1, 32])
    parser.add_argument("--rows-per-request", type=int, nargs="+", default=[1, 6])
    parser.add_argument("--logical-block", type=int, default=2176)
    parser.add_argument("--kernel-block", type=int, default=128)
    parser.add_argument("--dcp", type=int, default=4)
    parser.add_argument("--row-stride-factor", type=int, default=1, help="Use >1 for a sliced backing table.")
    args = parser.parse_args()
    if min(*args.max_model_len, *args.requests, *args.rows_per_request, args.dcp, args.row_stride_factor) <= 0:
        parser.error("context length, batch shape, DCP size and row stride must be positive")
    if args.kernel_block <= 0 or args.logical_block < args.kernel_block or args.logical_block % args.kernel_block:
        parser.error("logical block size must be a positive multiple of the kernel block size")
    torch.npu.set_device(0)
    for context in args.max_model_len:
        for requests in args.requests:
            for rows in args.rows_per_request:
                benchmark(context, requests, rows, args)


if __name__ == "__main__":
    main()
