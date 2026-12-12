# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compare planning plus gathering a V4.1 replay suffix on Ascend."""

import argparse
import json
import math
import statistics
import time

import torch

from vllm_ascend.attention.dsa_v41 import build_replay_swa_slots, gather_replay_swa_cache


def make_case(num_reqs, capacity, page, num_layers):
    rng = torch.Generator().manual_seed(13)
    caches = [torch.randn((2048, page, 1, 512), device="npu", dtype=torch.bfloat16) for _ in range(num_layers)]
    table = torch.randint(1, 2048, (num_reqs, 1024), generator=rng, dtype=torch.int32).npu()
    starts = torch.randint(1024, 65000, (num_reqs,), generator=rng, dtype=torch.int32).npu()
    lengths = starts + torch.randint(1, capacity + 1, (num_reqs,), generator=rng, dtype=torch.int32).npu()

    def baseline():
        positions = starts[:, None] + torch.arange(capacity, device=starts.device)
        positions = torch.minimum(positions, lengths[:, None] - 1).clamp_min(0)
        blocks = table.gather(1, positions.div(page, rounding_mode="floor").long()).long()
        offsets = positions.remainder(page).long()
        return tuple(cache[blocks, offsets].reshape(-1, page, 1, 512) for cache in caches)

    def candidate():
        slots = build_replay_swa_slots(table, starts, lengths, page, capacity // page)
        return tuple(gather_replay_swa_cache(cache, slots) for cache in caches)

    for ref, actual in zip(baseline(), candidate()):
        torch.testing.assert_close(actual.cpu(), ref.cpu(), atol=0, rtol=0)
    return baseline, candidate


def measure(fn, iterations):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(iterations):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * iterations)


def summary(samples):
    return {
        "mean_us": statistics.mean(samples),
        "median_us": statistics.median(samples),
        "p95_us": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=60)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=12)
    args = parser.parse_args()
    if min(args.pairs, args.rounds, args.iterations) < 1:
        parser.error("pairs, rounds, and iterations must be positive")
    torch.npu.set_device(0)
    torch.manual_seed(13)
    page = 128
    results = []
    for num_reqs, capacity in [(1, 256), (4, 256), (16, 256), (32, 256), (16, 1024), (32, 2048)]:
        for num_layers in (1, 4):
            baseline, candidate = make_case(num_reqs, capacity, page, num_layers)
            for round_id in range(args.rounds):
                measure(baseline, 12)
                measure(candidate, 12)
                samples = []
                for pair in range(args.pairs):
                    if (pair + round_id) % 2:
                        new = measure(candidate, args.iterations)
                        old = measure(baseline, args.iterations)
                    else:
                        old = measure(baseline, args.iterations)
                        new = measure(candidate, args.iterations)
                    samples.append((old, new))
                before, after = zip(*samples)
                results.append(
                    {
                        "requests": num_reqs,
                        "rows_per_request": capacity,
                        "layers": num_layers,
                        "round": round_id + 1,
                        "baseline": summary(before),
                        "candidate": summary(after),
                        "paired_samples_us": samples,
                    }
                )
    print(json.dumps({"device": torch.npu.get_device_name(0), "arguments": vars(args), "results": results}, indent=2))


if __name__ == "__main__":
    main()
