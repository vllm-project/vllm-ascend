# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure current-stream host staging before MRV2 Engram graph replay."""

import argparse
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel, try_stage_graph_inputs


def timed(fn, loops):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(loops):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / loops / 1000


def benchmark(capacity, active, depth, pairs, loops):
    tokens = torch.randint(0, 100000, (capacity, 8192), dtype=torch.int32, device="npu")
    computed = torch.randint(0, 8193, (capacity,), dtype=torch.int32, device="npu")
    computed[:3] = torch.arange(3, dtype=torch.int32, device="npu")
    mapping = torch.randperm(capacity, dtype=torch.int64, device="npu")[:active]
    query = torch.arange(active + 1, dtype=torch.int32, device="npu") * 6
    valid_tokens = active * 6
    window = torch.empty((capacity, depth), dtype=torch.int32, device="npu")
    graph_query = torch.empty(capacity + 1, dtype=torch.int32, device="npu")
    valid_count = torch.empty(1, dtype=torch.int32, device="npu")

    def baseline():
        _gather_lookback_kernel[(capacity,)](
            window,
            mapping,
            computed,
            tokens,
            tokens.stride(0),
            active,
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )
        graph_query.fill_(valid_tokens)
        graph_query[: active + 1].copy_(query)
        valid_count.fill_(valid_tokens)

    def candidate():
        assert try_stage_graph_inputs(
            window, mapping, computed, tokens, active, query, graph_query, valid_count, valid_tokens
        )

    baseline()
    expected = tuple(t.cpu().clone() for t in (window, graph_query, valid_count))
    candidate()
    assert all(torch.equal(t.cpu(), ref) for t, ref in zip((window, graph_query, valid_count), expected))
    functions = {"baseline": baseline, "candidate": candidate}
    for fn in functions.values():
        timed(fn, loops)
    records = []
    for round_id in range(3):
        samples = {name: [] for name in functions}
        for pair in range(pairs):
            order = list(functions) if (pair + round_id) % 2 == 0 else list(reversed(functions))
            for name in order:
                samples[name].append(timed(functions[name], loops))
        result = {
            "capacity": capacity,
            "active": active,
            "depth": depth,
            "round": round_id,
            "median_us": {name: statistics.median(values) for name, values in samples.items()},
            "mean_us": {name: statistics.mean(values) for name, values in samples.items()},
            "p95_us": {name: sorted(values)[int(0.95 * (len(values) - 1))] for name, values in samples.items()},
            "samples_us": samples,
        }
        records.append(result)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=45)
    parser.add_argument("--loops", type=int, default=20)
    parser.add_argument("--output", default="engram_graph_inputs.json")
    args = parser.parse_args()
    torch.manual_seed(12345)
    torch.npu.set_device(0)
    records = []
    for case in ((32, 1, 2), (128, 32, 2), (128, 128, 2), (512, 32, 2), (512, 512, 2), (1024, 128, 2), (129, 128, 3)):
        group = benchmark(*case, args.pairs, args.loops)
        records.extend(group)
        for record in group:
            print(json.dumps({key: value for key, value in record.items() if key != "samples_us"}), flush=True)
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump(records, output, indent=2)


if __name__ == "__main__":
    main()
