#!/usr/bin/env python3
"""验证 MTP3 C8 sorted QLI 与官方 QLI 的 TopK 集合完全一致。"""

from __future__ import annotations

import argparse
import statistics

import torch
import torch_npu  # type: ignore  # noqa: F401

import kvcache_scatter_copy_custom_ops  # noqa: F401
from test_fused_li_manage_mtp_c8 import make_case
from _utils import require_a5


TOPK = 2048


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--source-len", type=int, default=8192)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--allow-non-a5", action="store_true")
    return parser.parse_args()


def launch_sorted(case, output: torch.Tensor) -> None:
    torch.ops.nanovllm_dsa.quant_lightning_indexer_sorted_out.default(
        case.query,
        case.key,
        case.weights,
        case.query_scale,
        case.key_scale,
        case.actual_q,
        case.candidate_lens,
        case.block_table,
        output,
    )


def launch_official(case, output: torch.Tensor) -> None:
    torch.ops.nanovllm_dsa.quant_lightning_indexer_c8_out.default(
        case.query,
        case.key,
        case.weights,
        case.query_scale,
        case.key_scale,
        case.actual_q,
        case.candidate_lens,
        case.block_table,
        output,
    )


def benchmark_us(launch, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        launch()
    torch.npu.synchronize()
    starts = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.npu.Event(enable_timing=True) for _ in range(iters)]
    for start, end in zip(starts, ends):
        start.record()
        launch()
        end.record()
    ends[-1].synchronize()
    samples = [
        float(start.elapsed_time(end)) * 1000.0
        for start, end in zip(starts, ends)
    ]
    return statistics.mean(samples), statistics.median(samples)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size 必须为正数")
    if args.source_len < 8192 or args.source_len % 128:
        raise ValueError("source-len 必须是大于等于 8192 的 128 倍数")
    if args.warmup < 0 or args.iters <= 0:
        raise ValueError("warmup 必须非负且 iters 必须为正数")
    device = torch.device(args.device)
    torch_npu.npu.set_device(device)
    require_a5(device, args.allow_non_a5)

    case = make_case(
        device=device,
        batch=args.batch_size,
        heads=32,
        source_len=args.source_len,
        query_counts=[4] * args.batch_size,
        budgets=[8192] * args.batch_size,
        miss_range=(0, 0),
        pool_extra=1,
        seed=20260904,
    )
    output = torch.full(
        (args.batch_size * 4, 1, TOPK),
        -1,
        dtype=torch.int32,
        device=device,
    )
    result = launch_sorted(case, output)
    if result is not None:
        raise AssertionError("caller-owned sorted QLI 不应返回 output alias")
    torch_npu.npu.synchronize()

    actual = output.reshape(-1, TOPK).cpu()
    expected = torch.sort(case.native_topk.cpu(), dim=1).values
    ordered = bool(torch.all(actual[:, 1:] >= actual[:, :-1]))
    actual_set_order = torch.sort(actual, dim=1).values
    set_mismatch = int((actual_set_order != expected).sum())
    order_mismatch = int((actual != expected).sum())
    if set_mismatch:
        first_row = int(
            torch.nonzero(
                torch.any(actual_set_order != expected, dim=1),
                as_tuple=False,
            )[0]
        )
        raise AssertionError(
            "sorted QLI 与官方 QLI 的 TopK 集合不一致："
            f"set_mismatch={set_mismatch} order_mismatch={order_mismatch} "
            f"ordered={int(ordered)} first_row={first_row} "
            f"actual_head={actual[first_row, :8].tolist()} "
            f"expected_head={expected[first_row, :8].tolist()}"
        )
    if not ordered:
        raise AssertionError(
            "sorted QLI TopK 集合正确，但输出没有保持全局升序："
            f"order_mismatch={order_mismatch}"
        )

    meta_output = torch.empty(
        (args.batch_size * 4, 1, TOPK), dtype=torch.int32, device="meta"
    )
    meta_result = (
        torch.ops.nanovllm_dsa.quant_lightning_indexer_sorted_out.default(
            torch.empty(
                (args.batch_size * 4, 32, 128),
                dtype=torch.float8_e4m3fn,
                device="meta",
            ),
            torch.empty(
                (args.source_len // 128, 128, 1, 128),
                dtype=torch.float8_e4m3fn,
                device="meta",
            ),
            torch.empty(
                (args.batch_size * 4, 32),
                dtype=torch.bfloat16,
                device="meta",
            ),
            torch.empty(
                (args.batch_size * 4, 32), dtype=torch.float32, device="meta"
            ),
            torch.empty(
                (args.source_len // 128, 128, 1),
                dtype=torch.float32,
                device="meta",
            ),
            torch.empty((args.batch_size,), dtype=torch.int32, device="meta"),
            torch.empty((args.batch_size,), dtype=torch.int32, device="meta"),
            torch.empty(
                (args.batch_size, args.source_len // 128),
                dtype=torch.int32,
                device="meta",
            ),
            meta_output,
        )
    )
    if meta_result is not None:
        raise AssertionError("sorted QLI Meta 路径不应返回 output alias")

    official_output = torch.empty_like(output)
    official_avg_us, official_p50_us = benchmark_us(
        lambda: launch_official(case, official_output),
        args.warmup,
        args.iters,
    )
    sorted_avg_us, sorted_p50_us = benchmark_us(
        lambda: launch_sorted(case, output),
        args.warmup,
        args.iters,
    )
    print(
        "A5_QUANT_LIGHTNING_INDEXER_SORTED_PERF "
        f"batch={args.batch_size} rows={args.batch_size * 4} "
        f"source_len={args.source_len} "
        f"official_avg_us={official_avg_us:.3f} "
        f"official_p50_us={official_p50_us:.3f} "
        f"sorted_avg_us={sorted_avg_us:.3f} "
        f"sorted_p50_us={sorted_p50_us:.3f} "
        f"p50_overhead_us={sorted_p50_us - official_p50_us:.3f} "
        f"p50_ratio={sorted_p50_us / official_p50_us:.4f} "
        f"warmup={args.warmup} iters={args.iters} event_only=1",
        flush=True,
    )
    print(
        "A5_QUANT_LIGHTNING_INDEXER_SORTED_TEST "
        f"batch={args.batch_size} rows={args.batch_size * 4} "
        f"source_len={args.source_len} ordered=1 set_equal=1 passed=1",
        flush=True,
    )


if __name__ == "__main__":
    main()
