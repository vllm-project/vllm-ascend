# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Throughput benchmark for the HiSparse gather_row implementations.

Run in a fresh process. Three configurations are reported:

* ``cpu``  - the standalone host library (``libgather_row_cpu.so``) copying
  host memory to host memory. This is the host-resident cache (Engram-style)
  path; the CPU-driven host-to-device variant is
  ``benchmarks/benchmark_gather_row_h2d.py``.
* ``npu``  - the Triton ``gather_rows_kernel`` with a device-resident source.
  This is the kernel's own bandwidth, not the production path.
* ``npu-host`` - the same Triton kernel with the production host-mapped source.
  It is bounded by the PCIe link, which is the real ceiling of the HiSparse
  host-cache gather.

The ``cpu`` column needs no NPU and no CANN. The two ``npu`` columns need a
device and ``--npu``.

Example:
    python benchmarks/benchmark_gather_row.py --rows 32 --topk 512
    python benchmarks/benchmark_gather_row.py --npu --rows 256 --topk 512
"""

import argparse
import time

ROW_BYTES = 512
HOT_BLOCK = 8


def time_cpu(run, iters):
    for _ in range(3):
        run()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(iters):
            run()
        samples.append((time.perf_counter() - start) / iters)
    return min(samples)


def bench_cpu(rows, topk, row_bytes, host_rows, hot_rows, iters):
    import torch

    from vllm_ascend.hisparse.gather_row import gather_row

    generator = torch.Generator().manual_seed(rows * 1000 + topk)
    host = torch.randint(0, 256, (host_rows, row_bytes), generator=generator, dtype=torch.uint8)
    # Dense hot cache: gather_row accepts a padded block stride, but the packed
    # layout is what the Host pool allocates in production.
    hot = torch.zeros(hot_rows * row_bytes, dtype=torch.uint8)
    src = torch.randint(0, host_rows, (rows, topk), generator=generator, dtype=torch.int32)
    dst = torch.randint(0, hot_rows, (rows, topk), generator=generator, dtype=torch.int32)
    counts = torch.full((rows,), topk, dtype=torch.int32)

    def run():
        gather_row(
            host,
            hot,
            src,
            dst,
            counts=counts,
            host_rows=host_rows,
            hot_rows=hot_rows,
            row_bytes=row_bytes,
            hot_block=HOT_BLOCK,
            hot_stride_bytes=HOT_BLOCK * row_bytes,
        )

    seconds = time_cpu(run, iters)
    work = rows * topk * row_bytes
    print(
        f"cpu      {rows:>5} x {topk:<5} {work / 1e6:8.1f} MB {seconds * 1e3:9.3f} ms {work / seconds / 1e9:7.1f} GB/s"
    )


def bench_npu(rows, topk, row_bytes, host_rows, hot_rows, iters, host_mapped):
    import torch
    import torch_npu  # noqa: F401

    from vllm_ascend.hisparse.host_pool import allocate_mapped_host
    from vllm_ascend.ops.triton.hisparse import gather_rows_kernel
    from vllm_ascend.utils import enable_custom_op

    enable_custom_op()
    mapped = allocate_mapped_host((host_rows, row_bytes), torch.uint8)
    mapped.fill_(7)
    if host_mapped:
        address = mapped._hisparse_registration.address_of(mapped)
        label = "npu-host"
    else:
        device_host = mapped.npu()
        address = device_host.data_ptr()
        label = "npu     "

    generator = torch.Generator().manual_seed(rows * 1000 + topk)
    src = torch.randint(0, host_rows, (rows, topk), generator=generator, dtype=torch.int32).npu()
    dst = torch.randint(0, hot_rows, (rows, topk), generator=generator, dtype=torch.int32).npu()
    counts = torch.full((rows,), topk, dtype=torch.int32, device="npu")
    hot = torch.zeros(hot_rows * row_bytes, dtype=torch.uint8, device="npu")

    def run():
        gather_rows_kernel[(topk, rows)](
            address,
            hot,
            src,
            dst,
            counts,
            src,
            src,
            src,
            HOST_ROWS=host_rows,
            HOT_ROWS=hot_rows,
            ROW_BYTES=row_bytes,
            HOT_BLOCK=HOT_BLOCK,
            HOT_STRIDE_BYTES=HOT_BLOCK * row_bytes,
            TOP_K=topk,
            ATTENTION_BLOCK=HOT_BLOCK,
            HAS_ATTENTION=False,
            HAS_STATE=False,
            BLOCK=row_bytes,
            PARALLEL_COLUMNS=topk,
            multibuffer=False,
        )

    for _ in range(3):
        run()
    torch.npu.synchronize()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(iters):
            run()
        torch.npu.synchronize()
        samples.append((time.perf_counter() - start) / iters)
    seconds = min(samples)
    work = rows * topk * row_bytes
    print(
        f"{label} {rows:>5} x {topk:<5} {work / 1e6:8.1f} MB {seconds * 1e3:9.3f} ms {work / seconds / 1e9:7.1f} GB/s"
    )
    mapped._hisparse_registration.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--topk", type=int, default=512)
    parser.add_argument("--row-bytes", type=int, default=ROW_BYTES)
    parser.add_argument("--host-rows", type=int, default=32768)
    parser.add_argument("--hot-rows", type=int, default=32768)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--npu", action="store_true", help="also run the Triton kernel (device source and host-mapped source)"
    )
    args = parser.parse_args()

    print("engine    rows x topk      work       time       bandwidth")
    bench_cpu(args.rows, args.topk, args.row_bytes, args.host_rows, args.hot_rows, args.iters)
    if args.npu:
        bench_npu(args.rows, args.topk, args.row_bytes, args.host_rows, args.hot_rows, args.iters, host_mapped=False)
        bench_npu(args.rows, args.topk, args.row_bytes, args.host_rows, args.hot_rows, args.iters, host_mapped=True)


if __name__ == "__main__":
    main()
