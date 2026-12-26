# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired synchronized latency for native V4.1 C2 batch metadata."""

import argparse
import json
import statistics
import time
from functools import partial

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.c2_batch_lengths import try_build_c2_batch_lengths


def original(source, seq_lens, cache_lens, residual, live):
    seq_lens.copy_(source)
    if live < seq_lens.numel():
        seq_lens[live:].zero_()
    torch.div(seq_lens, 2, rounding_mode="floor", out=cache_lens)
    torch.remainder(seq_lens, 2, out=residual)


def candidate(source, seq_lens, cache_lens, residual, live):
    if not try_build_c2_batch_lengths(source, seq_lens, cache_lens, residual, live):
        raise RuntimeError("C2 batch-length fusion did not dispatch")


def _capture(call, repeats):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(repeats):
            call()
    return graph


def _paired_samples(calls, mode, pairs, repeats):
    graphs = [_capture(call, repeats) for call in calls] if mode == "graph" else []
    samples = [[], []]
    for pair in range(pairs):
        for index in (0, 1) if pair % 2 == 0 else (1, 0):
            start = time.perf_counter_ns()
            if graphs:
                graphs[index].replay()
            else:
                for _ in range(repeats):
                    calls[index]()
            torch.npu.synchronize()
            samples[index].append((time.perf_counter_ns() - start) / (1000 * repeats))
    return samples


def _summary(samples):
    ordered = sorted(samples)
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "p95_us": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=45)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    records = []
    for capacity, live in ((1, 1), (8, 6), (32, 32), (64, 48), (128, 128), (256, 192), (512, 512), (1024, 768)):
        source = torch.randint(0, 262144, (capacity,), dtype=torch.int32, device="npu")
        before = tuple(torch.empty_like(source) for _ in range(3))
        after = tuple(torch.empty_like(source) for _ in range(3))
        calls = (partial(original, source, *before, live), partial(candidate, source, *after, live))
        for call in calls:
            for _ in range(5):
                call()
        torch.npu.synchronize()
        for mode in ("eager", "graph"):
            for round_idx in range(args.rounds):
                source.add_(1)
                for call in calls:
                    call()
                torch.npu.synchronize()
                assert all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(before, after))
                baseline, optim = _paired_samples(calls, mode, args.pairs, args.repeats)
                base, new = _summary(baseline), _summary(optim)
                record = {
                    "capacity": capacity,
                    "live": live,
                    "mode": mode,
                    "round": round_idx + 1,
                    "baseline": base,
                    "candidate": new,
                    "median_reduction_pct": 100 * (1 - new["median_us"] / base["median_us"]),
                }
                records.append(record)
                print(json.dumps(record), flush=True)
                assert all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(before, after))
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump({"settings": vars(args), "records": records}, handle, indent=2)


if __name__ == "__main__":
    main()
