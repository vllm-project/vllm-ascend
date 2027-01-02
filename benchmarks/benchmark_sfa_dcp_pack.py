# SPDX-License-Identifier: Apache-2.0
"""Measure compact KV packing before HCCL on a single Ascend device."""

import json
import statistics
import time

import torch
import torch_npu  # noqa: F401

from vllm_ascend.attention.context_parallel.sfa_dcp_utils import pack_sfa_dcp_history


def measure(fn, calls):
    start = time.perf_counter_ns()
    for _ in range(calls):
        _out = fn()
    torch.npu.synchronize()
    return (time.perf_counter_ns() - start) / (calls * 1000)


def run(pages, dtype):
    size = 2 * pages
    nope = torch.randn(size, 128, 1, 512, dtype=dtype, device="npu")
    rope = torch.randn(size, 128, 1, 64, dtype=dtype, device="npu")
    ids = torch.arange(0, size, 2, device="npu", dtype=torch.int32)

    def baseline():
        return torch.cat((nope.index_select(0, ids), rope.index_select(0, ids)), dim=-1)

    def fused():
        return pack_sfa_dcp_history(nope, rope, ids)

    torch.npu.synchronize()
    first_us = measure(fused, 1)
    for _ in range(2):
        assert torch.equal(baseline().view(torch.int16), fused().view(torch.int16))
        ids.add_(1)
        torch.npu.synchronize()
    ids.sub_(2)
    samples = [[], []]
    peaks = []
    for fn in (baseline, fused):
        measure(fn, 10)
        torch.npu.reset_peak_memory_stats()
        allocated = torch.npu.memory_allocated()
        measure(fn, 1)
        peaks.append(torch.npu.max_memory_allocated() - allocated)
    methods = (baseline, fused)
    for pair in range(60):
        for index in (pair % 2, 1 - pair % 2):
            samples[index].append(measure(methods[index], 16))
    return dict(
        pages=pages,
        dtype=str(dtype),
        first_us=first_us,
        peak_bytes=peaks,
        median_us=[statistics.median(x) for x in samples],
        mean_us=[statistics.mean(x) for x in samples],
        p95_us=[sorted(x)[56] for x in samples],
        samples_us=samples,
    )


if __name__ == "__main__":
    torch.manual_seed(17)
    torch.npu.set_device(0)
    for dtype in (torch.bfloat16, torch.float16):
        for pages in (512, 639, 640, 768, 1024, 1536, 2048):
            print(json.dumps(run(pages, dtype)), flush=True)
