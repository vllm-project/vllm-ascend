# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare replicated SFA DCP slot planning with the original tensor path."""

import argparse
import json
import statistics
import time
from functools import partial
from types import SimpleNamespace

import torch

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import build_sfa_dcp_replicated_slot_mapping


def baseline(metadata, table, output, page_size, device):
    num_reqs = metadata.num_reqs
    num_input_tokens = metadata.num_input_tokens
    num_actual_tokens = min(metadata.num_actual_tokens, num_input_tokens)
    output.fill_(-1)
    if num_reqs == 0 or num_actual_tokens == 0:
        return output
    tokens = torch.arange(num_input_tokens, dtype=torch.int32, device=device)
    req = torch.searchsorted(metadata.query_start_loc[1 : num_reqs + 1].contiguous(), tokens, right=True)
    valid = (tokens < num_actual_tokens) & (req < num_reqs)
    req = req.clamp(max=num_reqs - 1)
    positions = metadata.positions[:num_input_tokens].to(device=device, dtype=torch.int32)
    positions = torch.where(valid, positions, 0)
    logical = positions // page_size
    offsets = positions % page_size
    pages = table.flatten()[req * table.shape[1] + logical]
    output[:num_input_tokens] = torch.where(valid, pages * page_size + offsets, -1)
    return output


def summarize(samples):
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "p95_us": sorted(samples)[int(0.95 * (len(samples) - 1))],
    }


def measure(run, loops):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(loops):
        run()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * loops)


def capture(run):
    graph = torch.npu.NPUGraph()
    run()
    torch.npu.synchronize()
    with torch.npu.graph(graph):
        run()
    return graph


def benchmark(pairs, loops, rounds):
    device = torch.device("npu:0")
    shapes = [
        (1, 1, 1),
        (32, 32, 24),
        (128, 128, 96),
        (512, 1024, 700),
        (32, 2048, 2000),
        (128, 8192, 7600),
        (256, 16384, 15000),
        (1024, 32768, 30000),
    ]
    results = []
    for reqs, capacity, actual in shapes:
        ends = torch.arange(reqs + 1, dtype=torch.int32) * actual // reqs
        metadata = SimpleNamespace(
            num_reqs=reqs,
            num_input_tokens=capacity,
            num_actual_tokens=actual,
            query_start_loc=ends.to(device),
            positions=(torch.arange(capacity, dtype=torch.int64, device=device) * 17) % (1024 * 128),
        )
        table = torch.arange(reqs * 1024, dtype=torch.int32, device=device).reshape(reqs, 1024)
        out = torch.empty(capacity, dtype=torch.int32, device=device)
        old = partial(baseline, metadata, table, out, 128, device)
        new = partial(build_sfa_dcp_replicated_slot_mapping, metadata, table, out, 128, device)
        expected = old().clone()
        torch.testing.assert_close(new(), expected, rtol=0, atol=0)
        graphs = [capture(old), capture(new)]
        for graph in graphs:
            graph.replay()
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        for mode, funcs in (("eager", (old, new)), ("graph", tuple(graph.replay for graph in graphs))):
            for _ in range(10):
                funcs[0]()
                funcs[1]()
            for round_id in range(rounds):
                samples = [[], []]
                for pair in range(pairs):
                    for index in range(2) if pair % 2 == 0 else reversed(range(2)):
                        samples[index].append(measure(funcs[index], loops))
                result = dict(
                    reqs=reqs,
                    capacity=capacity,
                    actual=actual,
                    mode=mode,
                    round=round_id + 1,
                    baseline=summarize(samples[0]),
                    fused=summarize(samples[1]),
                )
                results.append(result)
                print(json.dumps(result), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=45)
    parser.add_argument("--loops", type=int, default=12)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", default="sfa-dcp-slots.json")
    args = parser.parse_args()
    with open(args.output, "w") as handle:
        json.dump(benchmark(args.pairs, args.loops, args.rounds), handle, indent=2)
