# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare Engram hash padding before all-gather on a single NPU.

Run from the candidate checkout with --baseline pointing to the original
parallel.py. The group returns its local input so no collective is timed.
"""

import argparse
import importlib.util
import json
import statistics
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.deepseek_v41.engram import parallel

CASES = ((0, 96), (1, 96), (32, 96), (95, 96), (96, 96), (256, 512), (1024, 2048))
PAIRS = 40
REPEATS = 12


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("baseline_parallel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(module, hashes, slot, capture):
    group = SimpleNamespace(all_gather=lambda local, dim: local)
    module.get_engram_dp_group = lambda: group
    module.engram_gathered_num_tokens = lambda: slot
    run = partial(module.gather_engram_hashes, hashes)

    for _ in range(10):
        run()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    before = torch.npu.memory_allocated()
    output = run()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated() - before
    if not capture:
        return run, peak
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = run()

    def replay():
        graph.replay()
        return output

    for _ in range(5):
        replay()
    return replay, peak


def measure(functions):
    events = [torch.npu.Event(enable_timing=True) for _ in range(3)]
    samples = [[], []]
    for pair in range(PAIRS):
        order = (0, 1) if pair % 2 == 0 else (1, 0)
        events[0].record()
        for index, side in enumerate(order):
            for _ in range(REPEATS):
                functions[side]()
            events[index + 1].record()
        events[-1].synchronize()
        for index, side in enumerate(order):
            samples[side].append(events[index].elapsed_time(events[index + 1]) * 1000 / REPEATS)
    return [
        dict(
            median_us=statistics.median(values),
            mean_us=statistics.mean(values),
            p95_us=statistics.quantiles(values, n=100, method="inclusive")[94],
        )
        for values in samples
    ]


def benchmark(modules, rows, slot, shape, capture, strided):
    width = shape[-1] * (2 if strided else 1)
    hashes = torch.empty((rows, *shape[:-1], width), dtype=torch.int32, device="npu")
    if strided:
        hashes = hashes[..., ::2]
    hashes.fill_(1)
    functions, peaks = zip(*(prepare(module, hashes, slot, capture) for module in modules))
    for value in (1, 7):
        hashes.fill_(value)
        expected = torch.full((slot, *shape), parallel.DEAD_ID, dtype=torch.int32)
        expected[:rows] = value
        for fn in functions:
            torch.testing.assert_close(fn().cpu(), expected, rtol=0, atol=0)
        assert torch.equal(hashes.cpu(), expected[:rows])
    result = measure(functions) if rows != slot else None
    return dict(rows=rows, slot=slot, shape=shape, graph=capture, strided=strided, peak_bytes=peaks, result=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    modules = (load_baseline(args.baseline), parallel)
    with torch.npu.stream(torch.npu.Stream()):
        for trial in range(args.rounds):
            for capture in (False, True):
                for shape in ((2, 24), (24,)):
                    for rows, slot in CASES:
                        data = benchmark(modules, rows, slot, shape, capture, False)
                        print(json.dumps(dict(trial=trial, **data)), flush=True)
                data = benchmark(modules, 32, 96, (2, 24), capture, True)
                print(json.dumps(dict(trial=trial, **data)), flush=True)


if __name__ == "__main__":
    main()
