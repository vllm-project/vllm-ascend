# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare old C2 packing with the fused wrapper at observed dense shapes.

Run on an idle NPU after stopping the model server and the capture launcher:
    python benchmarks/benchmark_pcp_c2_packing.py \
        --cases /tmp/pcp-c2-capture-01/observed_cases.json \
        --output /tmp/pcp-c2-packing.json

Only shapes/strides are observed. Values, indices and masks are synthetic.
No projection, collective, model execution or cold compilation is timed.
"""

import argparse
import importlib.metadata
import inspect
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path


def measure(torch, functions, warmup, rounds, iterations):
    samples = {name: {"stream_us": [], "wall_us": []} for name in functions}
    for function in functions.values():
        for _ in range(warmup):
            function()
    torch.npu.synchronize()
    # Alternate which implementation runs first to reduce ordering bias.
    for round_index in range(rounds):
        order = list(functions)
        if round_index % 2:
            order.reverse()
        for name in order:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            torch.npu.synchronize()
            wall_start = time.perf_counter_ns()
            start.record()
            for _ in range(iterations):
                functions[name]()
            end.record()
            torch.npu.synchronize()
            wall_us = (time.perf_counter_ns() - wall_start) / 1000 / iterations
            samples[name]["stream_us"].append(start.elapsed_time(end) * 1000 / iterations)
            samples[name]["wall_us"].append(wall_us)
    return {
        name: {
            metric: {"median": statistics.median(values), "min": min(values), "max": max(values), "raw": values}
            for metric, values in metrics.items()
        }
        for name, metrics in samples.items()
    }


def packing_functions(torch, pack, kv, scores, indices, valid, output, allocate):
    tokens = kv.shape[0]
    rows, packed_width = output.shape

    def old():
        # Exact former production sequence, including zero initialization.
        result = kv.new_zeros((rows, packed_width)) if allocate else output.zero_()
        if tokens:
            result.copy_(torch.cat((kv, scores), dim=-1).index_select(0, indices.clamp_max(tokens - 1)))
            valid_rows = valid & (indices < tokens)
            result.masked_fill_(~valid_rows[:, None], 0)
        return result

    def new():
        result = kv.new_empty((rows, packed_width)) if allocate else output
        return pack(kv, scores, indices, valid, result)

    return {"old": old, "new": new}


def read_cases(path):
    cases = json.loads(path.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a nonempty list of observed cases")
    for case in cases:
        tokens, rows, width = (int(case[key]) for key in ("tokens", "send_rows", "width"))
        if tokens < 0 or rows < 0 or width < 1:
            raise ValueError(f"Invalid dimensions: {case}")
        if case["kv_stride"] != [width, 1] or case["score_stride"] != [width, 1]:
            raise ValueError("This benchmark covers observed dense production projections only")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if min(args.warmup, args.rounds, args.iterations) < 1:
        parser.error("warmup, rounds and iterations must be positive")
    cases = read_cases(args.cases)

    # Lazy imports keep --help and input validation usable without an NPU stack.
    import torch
    import torch_npu  # noqa: F401

    from vllm_ascend.ops.triton.compressor.compressor_triton import pack_pcp_c2_rows

    torch.npu.set_device(args.device)
    torch.manual_seed(1234)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    versions = {}
    for package in ("torch", "torch-npu", "triton-ascend", "vllm", "vllm-ascend"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unknown"
    report = {
        "git_head": revision.stdout.strip(),
        "python": platform.python_version(),
        "versions": versions,
        "device": args.device,
        "device_name": torch.npu.get_device_name(),
        "operator_source": inspect.getsourcefile(pack_pcp_c2_rows),
        "settings": {"warmup": args.warmup, "rounds": args.rounds, "iterations": args.iterations},
        "scope": "Eager packing only; synthetic controls at observed dense shapes; no collectives or cold compilation",
        "controls": "indices cycle through valid tokens; every seventh row is masked with upper-bound index",
        "cases": [],
    }
    with torch.inference_mode():
        for case in cases:
            tokens, rows, width = (int(case[key]) for key in ("tokens", "send_rows", "width"))
            kv = torch.randn(tokens, width, device=args.device, dtype=torch.float32)
            scores = torch.randn_like(kv)
            indices = torch.arange(rows, device=args.device, dtype=torch.int64) % max(tokens, 1)
            valid = torch.ones(rows, device=args.device, dtype=torch.bool)
            valid[::7] = False
            indices[::7] = tokens
            output = kv.new_empty((rows, 2 * width))

            for allocate in (False, True):
                functions = packing_functions(torch, pack_pcp_c2_rows, kv, scores, indices, valid, output, allocate)
                # Exact bit comparison before timing, outside the timed region.
                expected = functions["old"]().cpu().view(torch.int32)
                actual = functions["new"]().cpu().view(torch.int32)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                timing = measure(torch, functions, args.warmup, args.rounds, args.iterations)
                stream_speedup = timing["old"]["stream_us"]["median"] / timing["new"]["stream_us"]["median"]
                wall_speedup = timing["old"]["wall_us"]["median"] / timing["new"]["wall_us"]["median"]
                entry = {
                    "shape": case,
                    "mode": "per_call_output_allocation" if allocate else "preallocated_output",
                    "output_exact_match": True,
                    "timing": timing,
                    "stream_speedup": stream_speedup,
                    "wall_speedup": wall_speedup,
                }
                report["cases"].append(entry)
                print(
                    f"T={tokens} S={rows} D={width} {entry['mode']}: "
                    f"stream old={timing['old']['stream_us']['median']:.3f}us "
                    f"new={timing['new']['stream_us']['median']:.3f}us "
                    f"speedup={stream_speedup:.3f}x; wall speedup={wall_speedup:.3f}x",
                    flush=True,
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
