# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare the grammar bitmask launcher with a source snapshot of its baseline."""

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.ops.triton.apply_grammar_bitmask import apply_grammar_bitmask_npu


def load_launcher(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.apply_grammar_bitmask_npu


def build_case(num_reqs, vocab, padded, dtype):
    generator = torch.Generator().manual_seed(42)
    stride = 4
    width = 4
    counts = torch.full((num_reqs,), width, dtype=torch.int32)
    if padded:
        counts[::3] = 1
        counts[1::3] = 2
    cu = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    req = torch.arange(num_reqs, dtype=torch.int32).repeat_interleave(width)
    pos = torch.arange(width, dtype=torch.int32).repeat(num_reqs)
    mapping = req * stride + pos
    masks = torch.randint(
        -(2**31),
        2**31 - 1,
        (len(req), math.ceil(vocab / 32) + 3),
        generator=generator,
        dtype=torch.int32,
    )
    masks[::3, :256] = 0
    masks[1::3, :256] = -1
    masks[2::3, :256] = 0x55555555
    logits = torch.rand((int(cu[-1]), vocab + 7), generator=generator).to(dtype)
    expected = logits.clone()
    active = pos < counts[req]
    rows = cu[req[active]] + pos[active]
    bit = 1 << torch.arange(32, dtype=torch.int32)
    blocked = ((masks[active, :, None] & bit) == 0).flatten(1)[:, :vocab]
    expected[rows, :vocab] = expected[rows, :vocab].masked_fill(blocked, -torch.inf)
    return logits, expected, [v.npu() for v in (mapping, cu, masks)], stride


def measure(function, iterations):
    start = time.perf_counter_ns()
    for _ in range(iterations):
        function()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (iterations * 1000)


def stats(values):
    return {
        "median_us": statistics.median(values),
        "mean_us": statistics.mean(values),
        "p95_us": sorted(values)[math.ceil(len(values) * 0.95) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    args = parser.parse_args()
    baseline = load_launcher(args.baseline)
    candidate = load_launcher(args.candidate) if args.candidate else apply_grammar_bitmask_npu
    results = []
    for num_reqs, vocab, padded, dtype in (
        (1, 151936, False, torch.bfloat16),
        (4, 151936, True, torch.bfloat16),
        (16, 151936, False, torch.bfloat16),
        (16, 151936, True, torch.bfloat16),
        (64, 151936, False, torch.bfloat16),
        (64, 151936, True, torch.bfloat16),
        (128, 151936, False, torch.bfloat16),
        (128, 151936, True, torch.bfloat16),
        (128, 129283, True, torch.float32),
    ):
        logits, expected, (mapping, cu, masks), stride = build_case(num_reqs, vocab, padded, dtype)
        target = logits.npu()
        calls = [
            partial(launcher, target, target.stride(0), mapping, cu, masks, masks.stride(0), vocab, stride)
            for launcher in (baseline, candidate)
        ]
        for call in calls:
            target.copy_(logits)
            call()
            torch.npu.synchronize()
            torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)

        for mode in ("eager", "aclgraph"):
            graphs = []
            runners = calls
            if mode == "aclgraph":
                for call in calls:
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        call()
                    graphs.append(graph)
                runners = [graph.replay for graph in graphs]
            for runner in runners:
                target.copy_(logits)
                runner()
                torch.npu.synchronize()
                torch.testing.assert_close(target.cpu(), expected, rtol=0, atol=0)
                measure(runner, 20)
            for round_index in range(args.rounds):
                paired = [[], []]
                for pair in range(args.pairs):
                    first = (pair + round_index) % 2
                    for index in (first, 1 - first):
                        paired[index].append(measure(runners[index], args.iterations))
                before, after = map(stats, paired)
                result = dict(
                    requests=num_reqs,
                    vocab=vocab,
                    padded=padded,
                    dtype=str(dtype),
                    mode=mode,
                    round=round_index + 1,
                    baseline=before,
                    candidate=after,
                    median_drop_pct=100 * (1 - after["median_us"] / before["median_us"]),
                )
                results.append(result)
                print(json.dumps(result), flush=True)
    args.output.write_text(
        json.dumps(
            dict(
                torch=torch.__version__,
                torch_npu=torch_npu.__version__,
                pairs=args.pairs,
                iterations=args.iterations,
                results=results,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
