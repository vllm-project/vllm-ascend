# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare EPLB source masks on one NPU. Run from the repository root.

Save the baseline tensor_ops.py and pass it with --baseline. The benchmark
measures mask preparation only, with no collectives or model execution.
"""

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from time import perf_counter_ns

import torch
import torch_npu  # noqa: F401

# Local rows, TP size, rank, source buffer length.
CASES = (
    (1, 1, 0, 4096),
    (32, 1, 0, 4096),
    (32, 4, 2, 4096),
    (33, 4, 1, 4096),
    (128, 8, 7, 1024),
    (512, 4, 3, 8192),
    (2048, 8, 5, 32768),
    (32, 4, 2, 32),
    (32, 4, 3, 125),
    (32, 4, 3, 128),
)


def measure(call, repeats):
    torch.npu.synchronize()
    begin = perf_counter_ns()
    for _ in range(repeats):
        call()
    torch.npu.synchronize()
    return (perf_counter_ns() - begin) / (repeats * 1000)


def benchmark(functions, case, graph, pairs, repeats):
    rows, tp, rank, capacity = case
    padding = torch.ones(capacity, dtype=torch.bool, device="npu")
    enabled = torch.tensor(True, device="npu")
    count = torch.tensor(rows * tp, device="npu")
    calls = [lambda fn=fn: fn(rows, count, enabled, is_padding=padding, tp_size=tp, tp_rank=rank) for fn in functions]
    for _ in range(10):
        outputs = [call() for call in calls]
    torch.npu.synchronize()
    if graph:
        graphs = [torch.npu.NPUGraph() for _ in calls]
        for index, (capture, call) in enumerate(zip(graphs, calls)):
            with torch.npu.graph(capture):
                outputs[index] = call()
        calls = [capture.replay for capture in graphs]

    start = 0 if capacity == rows else rows * rank
    for phase in range(3):
        source = torch.arange(capacity) % 3 == 0
        if phase == 1:
            source.fill_(True)
            source[: rows * tp - 1] = False
        padding.copy_(source)
        enabled.fill_(phase != 2)
        expected = torch.zeros(rows, dtype=torch.bool)
        if phase != 2:
            local = source[start : start + rows]
            expected[: local.numel()] = ~local
        for index, call in enumerate(calls):
            for _ in range(10):
                result = call()
            output = outputs[index] if graph else result
            torch.testing.assert_close(output.cpu(), expected)
        torch.testing.assert_close(padding.cpu(), source)

    enabled.fill_(True)
    for call in calls:
        for _ in range(10):
            call()
    timings = [[], []]
    for pair in range(pairs):
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            timings[index].append(measure(calls[index], repeats))
    values = torch.tensor(timings, dtype=torch.float64)
    medians = torch.quantile(values, 0.5, dim=1)
    return {
        "case": case,
        "graph": graph,
        "median_us": medians.tolist(),
        "p95_us": torch.quantile(values, 0.95, dim=1).tolist(),
        "reduction_pct": (100 * (1 - medians[1] / medians[0])).item(),
        "samples_us": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--repeats", type=int, default=16)
    args = parser.parse_args()
    paths = (args.baseline, Path("vllm_ascend/distributed/eplb/tensor_ops.py"))
    functions = [runpy.run_path(str(path))["make_allgather_mask"] for path in paths]
    torch.npu.set_device(0)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        results = [
            benchmark(functions, case, graph, args.pairs, args.repeats)
            for _ in range(args.rounds)
            for graph in (False, True)
            for case in CASES
        ]
    print(
        json.dumps(
            {
                "device": torch.npu.get_device_name(0),
                "torch": torch.__version__,
                "torch_npu": torch_npu.__version__,
                "sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths],
                "pairs": args.pairs,
                "repeats": args.repeats,
                "results": results,
            }
        )
    )


if __name__ == "__main__":
    main()
