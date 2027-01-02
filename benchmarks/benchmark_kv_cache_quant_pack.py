# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Benchmark A2 MX KV packing against raw device-to-host export.

Run with vLLM Ascend and torch_npu on Atlas A2:

    python3 benchmarks/benchmark_kv_cache_quant_pack.py --pages 1 8 32 128
    python3 benchmarks/benchmark_kv_cache_quant_pack.py --pages 32 128 --per-page

Timings include dispatch, output allocation (when packing) and synchronization.
Both export paths use a single copy into a preallocated pinned buffer. The peak
allocation includes the packed output and is measured outside the timed loop.
This full-page microbenchmark excludes graph replay, networking and serving.
"""

import argparse
import json
import statistics
import time

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.kv_cache_quant_pack import quantize_and_pack_kv_cache

ROWS = 128
PACKED_WIDTH = {"mxfp4_g16_bf16": 320, "mxfp8_g32_bf16": 544, "mxfp4_g32_e8m0": 68}
RAW_WIDTH = {"mxfp4_g16_bf16": 1024, "mxfp8_g32_bf16": 1024, "mxfp4_g32_e8m0": 130}


def median_ms(cases, warmup, repeats):
    samples = {name: [] for name in cases}
    order = list(cases)
    torch.npu.synchronize()
    for step in range(warmup + repeats):
        # Rotate the first case so frequency drift affects both paths.
        for name in order:
            start = time.perf_counter_ns()
            output = cases[name]()
            torch.npu.synchronize()
            elapsed = time.perf_counter_ns() - start
            if step >= warmup:
                samples[name].append(elapsed / 1e6)
            del output
        order = order[1:] + order[:1]
    return {name: round(statistics.median(values), 5) for name, values in samples.items()}


def run_case(args, layout, pages):
    raw_bytes = RAW_WIDTH[layout] * ROWS * pages
    packed_bytes = PACKED_WIDTH[layout] * ROWS * pages
    src = torch.full((raw_bytes,), 0x3F, dtype=torch.uint8, device="npu")
    rows = [ROWS] * pages
    if layout == "mxfp4_g32_e8m0":
        key_bytes = ROWS * 128 * pages
        offsets = [ROWS * 128 * i for i in range(pages)]
        scale_offsets = [key_bytes + ROWS * 2 * i for i in range(pages)]
    else:
        offsets = [ROWS * 1024 * i for i in range(pages)]
        scale_offsets = []

    raw_pinned = torch.empty(raw_bytes, dtype=torch.uint8, pin_memory=True)
    packed_pinned = torch.empty(packed_bytes, dtype=torch.uint8, pin_memory=True)

    def copy_raw():
        return raw_pinned.copy_(src, non_blocking=True)

    def pack_only():
        return quantize_and_pack_kv_cache(src, layout=layout, offsets=offsets, rows=rows, scale_offsets=scale_offsets)

    def pack_and_copy():
        packed = pack_only()
        packed_pinned.copy_(packed, non_blocking=True)
        return packed

    def pack_per_page():
        outputs = []
        for i, offset in enumerate(offsets):
            scales = [scale_offsets[i]] if layout == "mxfp4_g32_e8m0" else []
            outputs.append(
                quantize_and_pack_kv_cache(src, layout=layout, offsets=[offset], rows=[ROWS], scale_offsets=scales)
            )
        return outputs

    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    baseline = torch.npu.memory_allocated()
    probe = pack_only()
    if probe.ndim != 1 or probe.dtype != torch.uint8 or probe.device.type != "npu" or probe.numel() != packed_bytes:
        raise RuntimeError(f"unexpected packed tensor for {layout}: {probe.shape}, {probe.dtype}, {probe.device}")
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated() - baseline
    del probe

    cases = {"raw_d2h_ms": copy_raw, "pack_plus_d2h_ms": pack_and_copy, "pack_only_ms": pack_only}
    if args.per_page:
        cases["per_page_pack_only_ms"] = pack_per_page
    result = {
        "layout": layout,
        "pages": pages,
        "rows": ROWS,
        "raw_bytes": raw_bytes,
        "packed_bytes": packed_bytes,
        "reduction_pct": round(100.0 * (raw_bytes - packed_bytes) / raw_bytes, 2),
        "pack_peak_bytes": peak,
        **median_ms(cases, args.warmup, args.repeats),
    }
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", nargs="+", choices=tuple(PACKED_WIDTH), default=list(PACKED_WIDTH))
    parser.add_argument("--pages", nargs="+", type=int, default=[1, 8, 32, 128])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--per-page", action="store_true", help="also time one pack call per page")
    args = parser.parse_args()
    if any(pages <= 0 for pages in args.pages):
        parser.error("--pages values must be positive")
    if args.warmup < 0 or args.repeats <= 0:
        parser.error("--warmup must be non-negative and --repeats must be positive")
    torch.npu.set_device(args.device)
    for layout in args.layouts:
        for pages in args.pages:
            run_case(args, layout, pages)


if __name__ == "__main__":
    main()
