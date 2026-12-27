# SPDX-License-Identifier: Apache-2.0
"""Compare installed Moon and CANN filters on one Ascend device.

For an unvalidated A5 SKU, build the wheel with ``-DMOON_BENCHMARK_A5=ON``.
This opt-in build does not enable Moon in the normal worker path.
"""

import argparse
import importlib
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.device.hardware_profile import get_current_hardware_profile
from vllm_ascend.utils import AscendDeviceType, bootstrap_custom_op_env, get_ascend_device_type
from vllm_ascend.worker.v2.sample.moon_dispatch import SMALL_MAX_K

STATUS_WORDS_PER_ROW = 8


def measure(fn, repetitions):
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repetitions):
        fn()
    submitted = time.perf_counter_ns()
    torch.npu.synchronize()
    finished = time.perf_counter_ns()
    return [(t - start) / (1000 * repetitions) for t in (submitted, finished)]


def compare(x, k, p, ties, profile, top_k):
    ops = torch.ops._C_ascend
    op = ops._moon_device if top_k <= SMALL_MAX_K else ops._moon_wide

    def stock():
        return torch_npu.npu_top_k_top_p(x, k=k, p=p)

    def moon():
        return op(x, k, p)

    original = x.clone()
    ref = stock()
    actual, status = moon()
    torch.npu.synchronize()
    assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    assert torch.equal(original.view(torch.int32), x.view(torch.int32))
    repaired = int((status[: len(x) * STATUS_WORDS_PER_ROW : STATUS_WORDS_PER_ROW].cpu() == 0).sum())
    del original, ref, actual, status
    result = {"batch": len(x), "k": top_k, "mode": "K" if p is None else "KP", "tied_rows": ties, "repaired": repaired}
    methods = {"A": stock, "B": moon}
    samples = {"A": [], "B": []}
    for arm, fn in methods.items():
        measure(fn, 8)
        torch.npu.reset_peak_memory_stats()
        baseline = torch.npu.memory_allocated()
        before = torch.npu.memory_stats().get("inactive_split_bytes.all.current")
        measure(fn, 1)
        result[arm + "_peak_bytes"] = torch.npu.max_memory_allocated() - baseline
        after = torch.npu.memory_stats().get("inactive_split_bytes.all.current")
        result[arm + "_inactive_split_delta_bytes"] = None if before is None or after is None else after - before
    for arm in "ABBABAAB" * 2:
        samples[arm].append(measure(methods[arm], 8))
    for arm, timings in samples.items():
        result[arm + "_submit_us"], result[arm + "_wall_us"] = map(statistics.median, zip(*timings))
    print(json.dumps(result), flush=True)
    if profile:
        prof = torch_npu.profiler
        path = profile / f"k{top_k}_{len(x)}_{result['mode']}_{ties}"
        with prof.profile(
            activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
            on_trace_ready=prof.tensorboard_trace_handler(str(path)),
        ):
            for fn in methods.values():
                measure(fn, 16)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 16, 64, 128])
    parser.add_argument("--top-k", type=int, default=20, help="K for all rows, from 1 to 128")
    parser.add_argument("--profile", type=Path, help="Collect kernel traces after each timing run")
    args = parser.parse_args()
    if not 1 <= args.top_k <= 128:
        parser.error("K must be in [1, 128]")
    device = torch.npu.get_device_name()
    is_a5 = get_ascend_device_type() == AscendDeviceType.A5
    if not get_current_hardware_profile().supports_moon_sampling(device) and not is_a5:
        parser.error("Use an Ascend 910B3, 910_9382 or an A5 device with Moon kernels")
    bootstrap_custom_op_env()
    importlib.import_module("vllm_ascend.vllm_ascend_C")
    if not all(hasattr(torch.ops._C_ascend, name) for name in ("_moon_device", "_moon_wide")):
        parser.error("Moon kernels are not installed for this device")
    rng = torch.Generator().manual_seed(71)
    for b in args.batches:
        if not 1 <= b <= 128:
            parser.error("Batch sizes must be in [1, 128]")
        x = torch.randn((b, 248320), generator=rng).npu()
        k = torch.full((b,), args.top_k, dtype=torch.int32, device=x.device)
        p = torch.full((b,), 0.95, dtype=torch.float32, device=x.device)
        for ties in sorted({0, 1, b}):
            x[:ties].zero_()
            for prob in (None, p):
                compare(x, k, prob, ties, args.profile, args.top_k)


if __name__ == "__main__":
    main()
