# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end latency of the CPU-driven host-to-device gather.

``gather_row_h2d`` packs one hole-free destination run into a pinned staging
buffer on the CPU and moves it with a single contiguous DMA, so the host-to-device
bytes cross PCIe once. The shapes below are the ones the HiSparse planner
produces after packing miss columns to the front of every token row.

Three columns are timed, per call, as launch + synchronize:

* ``H2D(dev)``  - the slot maps are produced on the device (one D2H mirror and a
  stream sync per call),
* ``H2D(host)`` - the slot maps are already in host memory (no mirror, no sync),
* ``Triton``    - the production kernel reading a host-mapped cache.

The ``Triton`` column needs a host-mapped source, which is why it is opt-in.

Example:
    python benchmarks/benchmark_gather_row_h2d.py --rows 32 --topk 512
    python benchmarks/benchmark_gather_row_h2d.py --rows 256 --topk 512 --triton
"""

import argparse
import time

import numpy as np
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.gather_row import gather_row_h2d

ROW_BYTES = 512
HOT_BLOCK = 8


def _median(function, iterations):
    for _ in range(3):
        function()
        torch.npu.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        function()
        torch.npu.synchronize()
        samples.append(time.perf_counter() - start)
    samples.sort()
    return samples[len(samples) // 2]


def run_case(rows, topk, host_rows, iterations, with_triton):
    entries = rows * topk
    host_np = np.random.default_rng(rows * 1000 + topk).integers(0, 256, (host_rows, ROW_BYTES), dtype=np.uint8)
    host = torch.from_numpy(host_np)
    source = np.random.default_rng(1).integers(0, host_rows, (rows, topk), dtype=np.int32)
    destination = np.arange(entries, dtype=np.int32).reshape(rows, topk)
    counts = np.full((rows,), topk, dtype=np.int32)
    source_d = torch.from_numpy(source).npu()
    destination_d = torch.from_numpy(destination).npu()
    counts_d = torch.from_numpy(counts).npu()
    hot = torch.zeros(entries * ROW_BYTES, dtype=torch.uint8, device="npu")

    def h2d_plan_device():
        gather_row_h2d(
            host,
            hot,
            source_d,
            destination_d,
            counts=counts_d,
            host_rows=host_rows,
            hot_rows=entries,
            row_bytes=ROW_BYTES,
            hot_block=HOT_BLOCK,
            hot_stride_bytes=HOT_BLOCK * ROW_BYTES,
        )

    def h2d_plan_host():
        gather_row_h2d(
            host,
            hot,
            torch.from_numpy(source),
            torch.from_numpy(destination),
            counts=torch.from_numpy(counts),
            host_rows=host_rows,
            hot_rows=entries,
            row_bytes=ROW_BYTES,
            hot_block=HOT_BLOCK,
            hot_stride_bytes=HOT_BLOCK * ROW_BYTES,
        )

    seconds_device = _median(h2d_plan_device, iterations)
    seconds_host = _median(h2d_plan_host, iterations)
    payload = entries * ROW_BYTES
    print(
        f"{rows:>5} x {topk:<5} {payload / 1e6:8.1f} MB {seconds_device * 1e3:9.3f} {seconds_host * 1e3:9.3f}"
        f" {payload / seconds_host / 1e9:8.1f}",
        end="",
    )

    if with_triton:
        from vllm_ascend.hisparse.host_pool import allocate_mapped_host
        from vllm_ascend.ops.triton.hisparse import gather_rows_kernel

        mapped = allocate_mapped_host((host_rows, ROW_BYTES), torch.uint8)
        mapped.numpy()[:] = host_np
        address = mapped._hisparse_registration.address_of(mapped)
        columns = min(topk, 128)

        def triton():
            gather_rows_kernel[(columns, rows)](
                address,
                hot,
                source_d,
                destination_d,
                counts_d,
                source_d,
                source_d,
                source_d,
                HOST_ROWS=host_rows,
                HOT_ROWS=entries,
                ROW_BYTES=ROW_BYTES,
                HOT_BLOCK=HOT_BLOCK,
                HOT_STRIDE_BYTES=HOT_BLOCK * ROW_BYTES,
                TOP_K=topk,
                ATTENTION_BLOCK=HOT_BLOCK,
                HAS_ATTENTION=False,
                HAS_STATE=False,
                BLOCK=ROW_BYTES,
                PARALLEL_COLUMNS=columns,
                multibuffer=False,
            )

        try:
            seconds_triton = _median(triton, iterations)
            print(f" {seconds_triton * 1e3:9.3f} {seconds_host / seconds_triton:7.2f}x")
        finally:
            mapped._hisparse_registration.close()
    else:
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--host-rows", type=int, default=8192)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--triton", action="store_true", help="also time the Triton kernel (host-mapped source)")
    args = parser.parse_args()

    header = f"{'rows x topk':<14}{'payload':>12}{'H2D(dev)':>10}{'H2D(host)':>11}{'GB/s':>10}"
    if args.triton:
        header += f"{'Triton':>10}{'vs':>8}"
    print(header)
    run_case(args.rows, args.topk, args.host_rows, args.iters, args.triton)


if __name__ == "__main__":
    main()
