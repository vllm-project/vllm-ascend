# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark SFA replicated indexer tables with a saved baseline sfa_dcp_utils.py."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.context_parallel import sfa_dcp_utils
from vllm_ascend.ops.triton.dcp import sfa_dcp_table

# Requests, rank-local columns, DCP size, logical blocks per physical block.
CASES = (
    (1, 138, 8, 6),
    (30, 138, 8, 6),
    (32, 138, 8, 6),
    (33, 138, 8, 6),
    (1, 512, 2, 1),
    (32, 512, 2, 1),
    (36, 512, 2, 1),
    (37, 512, 2, 1),
    (128, 512, 2, 1),
    (16, 256, 4, 2),
    (64, 1024, 4, 1),
)


def measure(fn, repeats):
    torch.npu.synchronize()
    start = perf_counter_ns()
    for _ in range(repeats):
        fn()
    torch.npu.synchronize()
    return (perf_counter_ns() - start) / (repeats * 1000)


def compare(functions, case, graph, pairs, repeats):
    rows, width, dcp, sub = case
    cols = width * dcp
    local = torch.empty((rows, width), dtype=torch.int32, device="npu")
    lengths = torch.ones(rows, dtype=torch.int32, device="npu")
    columns = torch.arange(cols, dtype=torch.int32, device="npu")
    output = torch.empty((rows, cols), dtype=torch.int32, device="npu")
    local.fill_(1)
    with patch.object(sfa_dcp_table, "_replicated_table_kernel") as dispatch:
        dispatch.__getitem__.side_effect = sfa_dcp_table._OWNER.kernel.__getitem__
        sfa_dcp_utils.build_sfa_dcp_replicated_block_table(local, lengths, output, columns, dcp, sub)
        fused = bool(dispatch.__getitem__.call_count)
    calls = [lambda fn=fn: fn(local, lengths, output, columns, dcp, sub) for fn in functions]
    for _ in range(12):
        for call in calls:
            assert call() is output
    torch.npu.synchronize()
    if graph:
        graphs = [torch.npu.NPUGraph() for _ in calls]
        for capture, call in zip(graphs, calls):
            with torch.npu.graph(capture):
                call()
        calls = [capture.replay for capture in graphs]
    for phase in range(3):
        source = (torch.arange(rows * width, dtype=torch.int32).view(rows, width) + phase) % 8192
        active = torch.arange(rows) % 3 != phase
        local.copy_(source)
        lengths.copy_(active)
        pages = source.view(rows, -1, 1, sub)
        ranks = torch.arange(dcp, dtype=torch.int32).view(1, 1, -1, 1)
        expected = (pages + ((pages // sub) * (dcp - 1) + ranks) * sub).reshape(rows, cols)
        expected[~active] = 0
        for call in calls:
            output.fill_(-1)
            call()
            torch.testing.assert_close(output.cpu(), expected)
    samples = []
    for pair in range(pairs):
        timings = [0.0, 0.0]
        for i in (0, 1) if pair % 2 == 0 else (1, 0):
            timings[i] = measure(calls[i], repeats)
        samples.append(timings)
    return fused, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--aa", action="store_true")
    args = parser.parse_args()
    baseline = runpy.run_path(str(args.baseline))["build_sfa_dcp_replicated_block_table"]
    candidate = sfa_dcp_utils.build_sfa_dcp_replicated_block_table
    functions = (baseline, baseline if args.aa else candidate)
    sources = (args.baseline, Path(sfa_dcp_utils.__file__), Path(sfa_dcp_table.__file__))
    results = dict(
        device=torch.npu.get_device_name(0),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        pairs=args.pairs,
        repeats=args.repeats,
        aa=args.aa,
        cases=[],
    )
    for round_no in range(args.rounds):
        for graph in (False, True):
            for case in CASES:
                fused, samples = compare(functions, case, graph, args.pairs, args.repeats)
                data = torch.tensor(samples, dtype=torch.float64)
                summary = dict(
                    mean=data.mean(0).tolist(),
                    median=data.quantile(0.5, dim=0).tolist(),
                    p95=data.quantile(0.95, dim=0).tolist(),
                )
                results["cases"].append(
                    dict(round=round_no + 1, graph=graph, shape=case, fused=fused, us=summary, samples=samples)
                )
                args.output.write_text(json.dumps(results))
                print(round_no + 1, graph, case, summary["median"], flush=True)


if __name__ == "__main__":
    main()
