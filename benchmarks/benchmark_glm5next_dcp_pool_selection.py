# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired synchronized timings for the GLM KPool DCP selection builder."""

import argparse
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from vllm_ascend.ops.triton.glm5_next_cann_keypool import try_build_dcp_pool_selection


def baseline(positions, ends, table, query_ends, lengths, visible, output, ratio, dcp, rank, interleave):
    request_ids = torch.searchsorted(ends, query_ends)
    local_pools = get_dcp_local_seq_lens((positions + 1) // ratio, dcp, rank, interleave)
    local_pools.masked_fill_(request_ids == ends.numel(), 0)
    lengths.copy_(local_pools)
    visible.copy_(local_pools)
    torch.index_select(table, 0, request_ids.clamp_max_(ends.numel() - 1), out=output)
    output[:, 0].masked_fill_(local_pools == 0, 0)


def percentile95(samples):
    ordered = sorted(samples)
    return ordered[(95 * len(ordered) + 99) // 100 - 1]


def benchmark_case(rows, reqs, cols, ratio, dcp, rank, interleave, mode, args):
    generator = torch.Generator().manual_seed(10)
    active = rows - rows // 5
    counts = torch.bincount(torch.randint(reqs, size=(active,), generator=generator), minlength=reqs)
    ends = counts.cumsum(0).npu()
    positions = torch.randint(0, 128 * 1024, (rows,), generator=generator).npu()
    positions[active:] = -77
    table_backing = torch.randint(1, 50000, (reqs, cols + 16), dtype=torch.int32, generator=generator).npu()
    table = table_backing[:, :cols]
    query_ends = torch.arange(1, rows + 1, dtype=torch.int64, device=positions.device)
    lengths = torch.empty_like(positions)
    visible = torch.empty_like(positions, dtype=torch.int32)
    output = torch.empty((rows, cols), dtype=torch.int32, device=positions.device)

    def run_baseline():
        baseline(positions, ends, table, query_ends, lengths, visible, output, ratio, dcp, rank, interleave)

    def run_candidate():
        assert try_build_dcp_pool_selection(
            positions, ends, table, lengths, visible, output, ratio, dcp, rank, interleave
        )

    run_baseline()
    reference = [tensor.clone() for tensor in (lengths, visible, output)]
    run_candidate()
    assert all(torch.equal(actual, expected) for actual, expected in zip((lengths, visible, output), reference))
    torch.npu.synchronize()

    if mode == "graph":
        graphs = []
        for func in (run_baseline, run_candidate):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                func()
            graphs.append(graph)
        funcs = [graph.replay for graph in graphs]
    else:
        funcs = [run_baseline, run_candidate]

    for func in funcs:
        for _ in range(8):
            func()
        torch.npu.synchronize()

    results = []
    for round_idx in range(args.rounds):
        samples = [[], []]
        for pair in range(args.pairs):
            order = (0, 1) if (pair + round_idx) % 2 == 0 else (1, 0)
            for idx in order:
                torch.npu.synchronize()
                begin = time.perf_counter_ns()
                for _ in range(args.iterations):
                    funcs[idx]()
                torch.npu.synchronize()
                samples[idx].append((time.perf_counter_ns() - begin) / args.iterations / 1000)
        result = {
            "rows": rows,
            "requests": reqs,
            "columns": cols,
            "ratio": ratio,
            "dcp_size": dcp,
            "rank": rank,
            "interleave": interleave,
            "mode": mode,
            "round": round_idx + 1,
            "baseline_median_us": statistics.median(samples[0]),
            "candidate_median_us": statistics.median(samples[1]),
            "baseline_p95_us": percentile95(samples[0]),
            "candidate_p95_us": percentile95(samples[1]),
            "baseline_samples_us": samples[0],
            "candidate_samples_us": samples[1],
            "exact_outputs": True,
        }
        print({key: value for key, value in result.items() if not key.endswith("samples_us")}, flush=True)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=45)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--output", default="glm5next-dcp-pool-selection.json")
    args = parser.parse_args()
    torch.npu.set_device(0)
    results = []
    for shape in (
        (1, 1, 64, 4, 2, 0, 32),
        (8, 8, 128, 4, 2, 1, 32),
        (32, 16, 128, 4, 4, 3, 32),
        (128, 64, 512, 4, 4, 1, 32),
        (256, 128, 1024, 8, 4, 3, 16),
        (512, 128, 2048, 8, 8, 7, 16),
        (1024, 256, 2048, 4, 8, 0, 32),
    ):
        for mode in ("eager", "graph"):
            results.extend(benchmark_case(*shape, mode, args))
    with open(args.output, "w") as file:
        json.dump({"settings": vars(args), "device": torch.npu.get_device_name(0), "results": results}, file, indent=2)


if __name__ == "__main__":
    main()
