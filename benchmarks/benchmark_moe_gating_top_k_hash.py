# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Time the installed EPLB routing op. Run once per build on the same idle NPU."""

import argparse
import csv
import statistics
from pathlib import Path

import torch
import torch_npu

from vllm_ascend.utils import enable_custom_op

CASES = ((torch.float32, 256), (torch.bfloat16, 256), (torch.float32, 512))
EXTRA_CASES = ((torch.float32, 32), (torch.float32, 64), (torch.float32, 128))
# Include non-aligned row counts and table periods on either side of tile and wave boundaries.
EXTRA_SIZES = (
    (137, 1024),
    (513, 13),
    (511, 11),
    (64, 9),
    (256, 9),
    (1024, 9),
    (4097, 9),
    (257, 8),
    (2049, 8),
    (3, 7),
    (7, 7),
    (137, 7),
    (1024, 7),
    (1031, 7),
    (8193, 7),
    (512, 5),
    (33, 3),
    (256, 3),
    (1025, 3),
    (5, 1),
    (769, 1),
)
FLUSH_BYTES = 256 * 1024**2
B2B_CALLS = 32


def inputs(rows, experts, period, dtype, seed):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, experts, generator=rng).to(dtype)
    if period >= 128:
        # Rotate among one to three physical replicas per logical expert.
        counts = torch.randint(1, 4, (experts,), generator=rng)
        offsets = counts.cumsum(0) - counts
        order = torch.randperm(int(counts.sum()), generator=rng)
        slot = (torch.arange(period)[:, None] + torch.arange(experts)[None, :]) % counts
        table = order[offsets + slot]
    else:
        table = torch.stack([torch.randperm(experts, generator=rng) for _ in range(period)])
        table += torch.arange(period)[:, None] * experts
    bias = None
    if dtype == torch.bfloat16:
        bias = (torch.randn(experts, generator=rng.manual_seed(seed + 21)) * 0.2).to(dtype).npu()
    return x.npu(), table.int().npu(), bias


def latency_us(graph, flush, mode, rounds):
    # Queue the eviction and warmup ahead of each block, outside the event interval.
    count = 25 if mode == "graph25" else 1
    samples = 4 if mode == "graph25" else 2 * rounds
    events = [
        (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)) for _ in range(samples * count)
    ]
    for start, end in events:
        start.record()
        end.record()
    torch.npu.synchronize()
    for i, (start, end) in enumerate(events):
        if i % count == 0:
            for _ in range(5 if mode == "graph25" else 1):
                flush.add_(1)
            if mode != "cold":
                for _ in range(8 if mode == "graph25" else 1):
                    graph.replay()
        start.record()
        graph.replay()
        end.record()
    torch.npu.synchronize()
    repeats = B2B_CALLS if mode == "b2b" else 1
    times = [start.elapsed_time(end) * 1000 / repeats for start, end in events]
    return statistics.median(statistics.median(times[i : i + count]) for i in range(0, len(times), count))


def measure(rows, experts, period, dtype, norm, seed, flush, rounds):
    x, table, bias = inputs(rows, experts, period, dtype, seed)
    kwargs = dict(
        k=10 if experts == 512 else 8,
        k_group=4 if bias is not None else 1,
        group_count=8 if bias is not None else 1,
        group_select_mode=1,
        renorm=1,
        norm_type=norm,
        bias=bias,
        out_flag=False,
        routed_scaling_factor=1.0,
        eps=1e-20,
    )
    expected, logical, _ = torch_npu.npu_moe_gating_top_k(x, **kwargs)
    mapped = table[torch.arange(rows, device=x.device)[:, None] % period, logical.long()]

    def run():
        return torch.ops._C_ascend.moe_gating_top_k_hash(x, expert_replica_routing_table=table, **kwargs)

    for _ in range(3):
        run()
    torch.npu.synchronize()
    result = {}
    for repeats, modes in ((1, ("cold", "warm", "graph25")), (B2B_CALLS, ("b2b",))):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=torch.npu.current_stream()):
            for _ in range(repeats):
                weights, ids, _ = run()
        graph.replay()
        torch.npu.synchronize()
        for mode in modes:
            result[mode] = latency_us(graph, flush, mode, rounds)
        torch.testing.assert_close(ids, mapped, atol=0, rtol=0)
        torch.testing.assert_close(weights, expected, atol=1e-7, rtol=1e-6)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int, default=[1 << i for i in range(14)])
    parser.add_argument("--rounds", type=int, default=14)
    parser.add_argument("--captures", type=int, default=4, help="even number of captures, alternating seeds")
    parser.add_argument("--extended", action="store_true", help="add smaller expert counts and short periods")
    parser.add_argument("--output", type=Path, required=True, help="new CSV file, times in microseconds")
    args = parser.parse_args()
    if args.rounds < 1 or args.captures < 2 or args.captures % 2 or min(args.rows) < 1:
        parser.error("use positive rows and rounds and a positive even capture count")
    torch.npu.set_device(args.device)
    torch.npu.set_stream(torch.npu.Stream())
    if not enable_custom_op():
        raise RuntimeError("build and install the vLLM Ascend custom operators before benchmarking")
    flush = torch.zeros(FLUSH_BYTES // 4, dtype=torch.float32, device="npu")
    cases = CASES + EXTRA_CASES if args.extended else CASES
    sizes = [(rows, 1024) for rows in args.rows]
    if args.extended:
        sizes.extend(EXTRA_SIZES)
    measure(128, 256, 1024, torch.float32, 0, 173, flush, 2)
    with args.output.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["dtype", "experts", "rows", "period", "scoring", "cold_us", "warm_us", "graph25_us", "b2b_us"])
        for dtype, experts in cases:
            for rows, period in dict.fromkeys(sizes):
                for norm, scoring in enumerate(("softmax", "sigmoid")):
                    runs = [
                        measure(rows, experts, period, dtype, norm, seed, flush, args.rounds)
                        for seed in (173, 181) * (args.captures // 2)
                    ]
                    medians = [statistics.median(r[mode] for r in runs) for mode in ("cold", "warm", "graph25", "b2b")]
                    writer.writerow([dtype, experts, rows, period, scoring, *(round(t, 4) for t in medians)])
                    out.flush()


if __name__ == "__main__":
    main()
