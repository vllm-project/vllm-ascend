# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Paired NPU benchmark for the DeepSeek vision SWA metadata builder."""

import argparse
import json
import math
import statistics
import time
from importlib.metadata import version
from unittest.mock import patch

import torch

from vllm_ascend.attention import dsa_v1


def make_case(num_reqs, query_len, prefix_len, block_size):
    seq_len = prefix_len + query_len
    # A long table reflects allocator capacity rather than the live prefix.
    table_width = math.ceil(32768 / block_size)
    table = torch.randperm(num_reqs * table_width, dtype=torch.int32, generator=torch.Generator().manual_seed(0))
    table = table.view(num_reqs, table_width).npu()
    offsets = torch.arange(0, (num_reqs + 1) * query_len, query_len, dtype=torch.int32).npu()
    lengths = torch.full((num_reqs,), seq_len, dtype=torch.int32).npu()
    # Alternate image and text requests. Long chunks include two images.
    spans = [(prefix_len, prefix_len + min(query_len // 2, 1024) - 1)]
    if query_len >= 2048:
        spans.append((seq_len - 777, seq_len - 10))
    return (
        table,
        128,
        1024,
        block_size,
        offsets,
        lengths,
        dict.fromkeys(range(0, num_reqs, 2), spans),
        num_reqs * query_len,
    )


def summary(samples):
    return {
        "median_us": statistics.median(samples),
        "mean_us": statistics.mean(samples),
        "p95_us": sorted(samples)[math.ceil(0.95 * len(samples)) - 1],
    }


def measure_case(case, rounds, pairs):
    expand = dsa_v1.expand_vision_swa_indices
    assert expand is not None
    paths = {"baseline": None, "fused": expand}

    def invoke():
        return dsa_v1.build_vision_bidirectional_swa_indices(*case)

    outputs = {}
    for name, implementation in paths.items():
        with patch.object(dsa_v1, "expand_vision_swa_indices", implementation):
            for _ in range(5):
                result = invoke()
            torch.npu.synchronize()
            outputs[name] = [item.cpu() for item in result]
            del result
    for baseline, candidate in zip(outputs["baseline"], outputs["fused"]):
        torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)

    peak = {}
    for name, implementation in paths.items():
        with patch.object(dsa_v1, "expand_vision_swa_indices", implementation):
            before = torch.npu.memory_allocated()
            torch.npu.reset_peak_memory_stats()
            result = invoke()
            torch.npu.synchronize()
            peak[name] = torch.npu.max_memory_allocated() - before
            del result

    results = []
    for round_index in range(rounds):
        samples = {name: [] for name in paths}
        for pair in range(pairs):
            order = tuple(paths) if (round_index + pair) % 2 == 0 else tuple(reversed(paths))
            for name in order:
                with patch.object(dsa_v1, "expand_vision_swa_indices", paths[name]):
                    t0 = time.perf_counter_ns()
                    result = invoke()
                    torch.npu.synchronize()
                    samples[name].append((time.perf_counter_ns() - t0) / 1e3)
                    del result
        results.append({name: summary(values) for name, values in samples.items()})
    return {"peak_delta_bytes": peak, "rounds": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=60)
    args = parser.parse_args()
    torch.npu.set_device(0)
    report = {
        "device": torch.npu.get_device_name(0),
        "torch": torch.__version__,
        "torch_npu": version("torch-npu"),
        "triton_ascend": version("triton-ascend"),
        "pairs_per_round": args.pairs,
        "cases": [],
    }
    for num_reqs, query_len, prefix_len, block_size in (
        (1, 128, 0, 128),
        (1, 512, 0, 128),
        (2, 1024, 256, 32),
        (4, 2048, 8192, 64),
    ):
        case = make_case(num_reqs, query_len, prefix_len, block_size)
        result = measure_case(case, args.rounds, args.pairs)
        report["cases"].append(
            {
                "requests": num_reqs,
                "query_per_request": query_len,
                "prefix_per_request": prefix_len,
                "block_size": block_size,
                **result,
            }
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
