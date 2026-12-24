#!/usr/bin/env python3
"""对 production implicit DBA runtime 做通信/内核/内存类型 A/B。"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch_npu


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "torch_extension"))
from kvcache_scatter_copy_custom_ops import (  # noqa: E402
    SwappedCpuDuImplicitDbaRuntime,
)
from test_fused_li_manage_mtp_c8 import make_case as make_mtp_case  # noqa: E402


BATCH, QUERIES, TOPK = 32, 4, 2048
CACHE_BUDGET, UNION_CAPACITY, HCOMM_CAPACITY = 8192, 8192, 16384
ATTENTION_WIDTH = 2308
MODES = {
    "comm_only": 1,
    "kernel_local": 2,
    "kernel_swapped_no_commit": 3,
    "full": 0,
}
LOOKUP_ALGORITHMS = {
    "dense": 0,
    "slot_scalar": 1,
    "slot_neon": 2,
    "sort_merge": 4,
    "sorted_merge_neon": 5,
}
PRODUCER_ORDERS = ("topk_then_generation", "generation_then_topk")
INPUT_PATTERNS = (
    "synthetic_compact", "synthetic_random",
    "real_compact", "real_token_compact_slot_random",
    "real_token_random_slot_compact", "real_random",
)
REAL_LAYOUTS = {
    "real_compact": ("compact", "compact"),
    "real_token_compact_slot_random": ("compact", "random"),
    "real_token_random_slot_compact": ("random", "compact"),
    "real_random": ("random", "random"),
}
INPUT_PATTERN_ALIASES = {
    "synthetic": "synthetic_compact",
    "real_li": "real_random",
}


@dataclass
class Workload:
    state: torch.Tensor
    routes: torch.Tensor
    sorted_routes: torch.Tensor
    case: object | None
    union_topology: str
    address_layout: str
    token_layout: str
    slot_layout: str
    union_unique_p50: float
    union_hit_p50: float
    union_miss_p50: float


def int_list(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in value.split(",") if item)


def name_list(value: str) -> tuple[str, ...]:
    return tuple(item for item in value.split(",") if item)


def swapped(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch_npu.empty_with_swapped_memory(
        shape, dtype=torch.int32, device=device
    )


def percentile(values: torch.Tensor, quantile: float) -> float:
    return float(torch.quantile(values.flatten().to(torch.float64), quantile))


def add_percentiles(
    row: dict[str, float | int | str], name: str, values_ns: torch.Tensor
) -> None:
    values_us = values_ns.to(torch.float64) / 1000.0
    row[f"{name}_p50_us"] = percentile(values_us, 0.5)
    row[f"{name}_p90_us"] = percentile(values_us, 0.9)


def make_routes(misses: int) -> torch.Tensor:
    route = torch.cat((
        torch.arange(TOPK - misses, dtype=torch.int32),
        torch.arange(
            CACHE_BUDGET, CACHE_BUDGET + misses, dtype=torch.int32
        ),
    ))
    return route.repeat(BATCH * QUERIES, 1).view(
        BATCH * QUERIES, 1, TOPK
    )


def make_real_li_workload(args: argparse.Namespace, device: torch.device):
    case = make_mtp_case(
        device=device,
        batch=BATCH,
        heads=args.heads,
        source_len=args.candidate_length,
        query_counts=[QUERIES] * BATCH,
        budgets=[CACHE_BUDGET] * BATCH,
        miss_range=(args.misses, args.misses),
        pool_extra=7,
        seed=args.seed,
    )
    pool = case.initial_pool.cpu()
    state = torch.stack([
        pool[int(entry)].clone() for entry in case.req_entries_cpu
    ]).contiguous()
    state[state < 0] = -1
    return case, state


def summarize_workload(routes: torch.Tensor, state: torch.Tensor):
    unique_counts, hit_counts, miss_counts = [], [], []
    rows = routes.view(BATCH, QUERIES, TOPK)
    for request in range(BATCH):
        unique = torch.unique(rows[request]).to(torch.int64)
        hits = int((state[request, unique] >= 0).sum())
        unique_counts.append(unique.numel())
        hit_counts.append(hits)
        miss_counts.append(unique.numel() - hits)
    values = [
        torch.tensor(counts, dtype=torch.float64)
        for counts in (unique_counts, hit_counts, miss_counts)
    ]
    return tuple(percentile(value, 0.5) for value in values)


def make_synthetic_random(args: argparse.Namespace):
    generator = torch.Generator().manual_seed(args.seed + 101)
    routes = torch.empty((BATCH, QUERIES, TOPK), dtype=torch.int32)
    state = torch.full(
        (BATCH, args.candidate_length), -1, dtype=torch.int32
    )
    hit_count = TOPK - args.misses
    for request in range(BATCH):
        tokens = torch.randperm(
            args.candidate_length, generator=generator
        )[:CACHE_BUDGET + args.misses]
        route = tokens[:TOPK]
        routes[request] = route.to(torch.int32)
        resident = torch.cat((
            route[:hit_count], tokens[TOPK:CACHE_BUDGET + args.misses]
        ))
        state[request, resident] = torch.randperm(
            CACHE_BUDGET, generator=generator, dtype=torch.int32
        )
    return routes.view(BATCH * QUERIES, 1, TOPK), state


def remap_real_addresses(
    routes: torch.Tensor, state: torch.Tensor,
    token_layout: str, slot_layout: str,
):
    routes = routes.view(BATCH, QUERIES, TOPK)
    output_routes = torch.empty_like(routes)
    output_state = torch.full_like(state, -1)
    for request in range(BATCH):
        unique, inverse = torch.unique(
            routes[request].reshape(-1), sorted=True, return_inverse=True
        )
        unique = unique.to(torch.int64)
        hit_mask = state[request, unique] >= 0
        resident = torch.nonzero(state[request] >= 0).flatten()
        union_mask = torch.zeros(state.size(1), dtype=torch.bool)
        union_mask[unique] = True
        victims = resident[~union_mask[resident]]
        hit_count = int(hit_mask.sum())

        if token_layout == "compact":
            union_tokens = torch.arange(unique.numel(), dtype=torch.int64)
            victim_tokens = torch.arange(
                unique.numel(), unique.numel() + victims.numel(),
                dtype=torch.int64,
            )
            output_routes[request] = inverse.view(QUERIES, TOPK).to(torch.int32)
        else:
            union_tokens, victim_tokens = unique, victims
            output_routes[request] = routes[request]

        if slot_layout == "compact":
            hit_slots = torch.arange(hit_count, dtype=torch.int32)
            victim_slots = torch.arange(
                hit_count, CACHE_BUDGET, dtype=torch.int32
            )
        else:
            hit_slots = state[request, unique[hit_mask]]
            victim_slots = state[request, victims]
        output_state[request, union_tokens[hit_mask]] = hit_slots
        output_state[request, victim_tokens] = victim_slots
    return output_routes.view(BATCH * QUERIES, 1, TOPK), output_state


def make_workloads(
    args: argparse.Namespace, device: torch.device
) -> dict[str, Workload]:
    requested = set(args.input_patterns)
    result = {}

    def add(
        name, routes, state, topology, token_layout, slot_layout, case=None
    ):
        stats = summarize_workload(routes, state)
        address_layout = token_layout if token_layout == slot_layout else (
            f"token_{token_layout}_slot_{slot_layout}"
        )
        routes = routes.unsqueeze(0)
        result[name] = Workload(
            state, routes.to(device),
            torch.sort(routes, dim=-1).values.to(device), case, topology,
            address_layout, token_layout, slot_layout, *stats,
        )

    if requested & {"synthetic_compact", "synthetic_random"}:
        compact_routes = make_routes(args.misses)
        compact_state = torch.full(
            (BATCH, args.candidate_length), -1, dtype=torch.int32
        )
        compact_state[:, :CACHE_BUDGET] = torch.arange(
            CACHE_BUDGET, dtype=torch.int32
        )
        if "synthetic_compact" in requested:
            add(
                "synthetic_compact", compact_routes, compact_state,
                "synthetic", "compact", "compact",
            )
        if "synthetic_random" in requested:
            add(
                "synthetic_random", *make_synthetic_random(args),
                "synthetic", "random", "random",
            )
    if requested & REAL_LAYOUTS.keys():
        case, random_state = make_real_li_workload(args, device)
        random_routes = case.native_topk.cpu().to(torch.int32).view(
            BATCH * QUERIES, 1, TOPK
        )
        for name, (token_layout, slot_layout) in REAL_LAYOUTS.items():
            if name not in requested:
                continue
            if name == "real_random":
                routes, state, producer = random_routes, random_state, case
            else:
                routes, state = remap_real_addresses(
                    random_routes, random_state, token_layout, slot_layout
                )
                producer = None
            add(
                name, routes, state, "real", token_layout, slot_layout,
                producer,
            )
    return result


def launch_real_li(case, output: torch.Tensor, workers: int,
                   actual_q_by_requests: dict[int, torch.Tensor]) -> None:
    for begin in range(0, workers, 16):
        requests = min(16, workers - begin)
        token_begin = begin * QUERIES
        tokens = requests * QUERIES
        torch.ops.nanovllm_dsa.quant_lightning_indexer_c8_out.default(
            case.query.narrow(0, token_begin, tokens),
            case.key,
            case.weights.narrow(0, token_begin, tokens),
            case.query_scale.narrow(0, token_begin, tokens),
            case.key_scale,
            actual_q_by_requests[requests],
            case.candidate_lens.narrow(0, begin, requests),
            case.block_table.narrow(0, begin, requests),
            output.narrow(0, token_begin, tokens),
        )


def run_case(
    args: argparse.Namespace, device: torch.device,
    mode: str, workers: int, producer_order: str,
    lookup_algorithm: str, lookup_prefetch_distance: int,
    input_pattern: str, workload: Workload,
) -> dict[str, float | int | str]:
    steps = args.warmup + args.iterations
    active_groups = (workers + 15) // 16
    prefix = (2, 1)
    topk = swapped((*prefix, BATCH * QUERIES, 1, TOPK), device)
    source = swapped((*prefix, BATCH * QUERIES, TOPK), device)
    attention = swapped(
        (*prefix, BATCH * QUERIES, 1, ATTENTION_WIDTH), device
    )
    query_misses = swapped((*prefix, BATCH * QUERIES), device)
    hcomm_source = swapped((*prefix, BATCH, 1, HCOMM_CAPACITY), device)
    hcomm_dst = swapped(hcomm_source.shape, device)
    hcomm_count = swapped((*prefix, BATCH), device)
    union = [
        swapped((*prefix, BATCH, UNION_CAPACITY), device) for _ in range(6)
    ]
    hit_count = swapped((*prefix, BATCH), device)
    generation = torch_npu.empty_with_swapped_memory(
        (*prefix, 2), dtype=torch.int64, device=device
    )
    ready = torch_npu.empty_with_swapped_memory(
        (*prefix, 2), dtype=torch.int64, device=device
    )
    topk.fill_(-1)
    generation.zero_()
    ready.zero_()

    state = workload.state.view(1, 1, BATCH, -1).repeat(
        steps, 1, 1, 1
    )
    runtime = SwappedCpuDuImplicitDbaRuntime(
        first_cpu=args.first_cpu,
        state_commit_mode=args.state_commit_mode,
        commit_prefetch_distance=args.commit_prefetch_distance,
        ab_mode=MODES[mode],
        active_workers=workers,
        lookup_prefetch_distance=lookup_prefetch_distance,
        cpu_stride=args.cpu_stride,
        lookup_algorithm=LOOKUP_ALGORITHMS[lookup_algorithm],
    )
    runtime.register_graph_pipeline(
        topk, state,
        torch.full((BATCH,), CACHE_BUDGET, dtype=torch.int32),
        torch.full(
            (BATCH,), args.candidate_length, dtype=torch.int32
        ),
        source, attention, query_misses, hcomm_source, hcomm_dst,
        hcomm_count, *union, hit_count, generation, ready, steps,
    )
    generations = torch.zeros(2, dtype=torch.int64, device=device)
    actual_q_by_requests = {
        requests: torch.arange(
            QUERIES, requests * QUERIES + 1, QUERIES,
            dtype=torch.int32, device=device,
        )
        for requests in {min(16, workers), max(1, workers - 16)}
    }
    torch_npu.npu.synchronize()
    runtime.start()
    try:
        for step in range(steps):
            parity = step & 1
            topk[parity].fill_(-1)
            for group in range(active_groups):
                generations[group] = step * 2 + group + 1
            if producer_order == "generation_then_topk":
                generation[parity, 0].copy_(generations)
            if lookup_algorithm == "sorted_merge_neon":
                topk[parity].copy_(workload.sorted_routes)
            elif workload.case is not None:
                launch_real_li(
                    workload.case, topk[parity, 0], workers,
                    actual_q_by_requests,
                )
            else:
                topk[parity].copy_(workload.routes)
            if producer_order == "topk_then_generation":
                generation[parity, 0].copy_(generations)
            for group in range(active_groups):
                expected = step * 2 + group + 1
                if not runtime.wait_graph_ready(
                    parity, 0, group, expected, args.timeout_ms
                ):
                    raise TimeoutError(
                        f"mode={mode} workers={workers} step={step} "
                        f"group={group} generation={expected} timeout"
                    )
        runtime.wait_all()
        torch_npu.npu.synchronize()
    except BaseException:
        runtime.cancel()
        runtime.wait_all()
        raise

    profile, group_profile = runtime.profile_records()
    profile = profile[args.warmup :, 0, :workers]
    group_profile = group_profile[
        args.warmup :, 0, :active_groups
    ]
    first_poll = profile[..., 0].amin(dim=1)
    first_ready = profile[..., 1].amin(dim=1)
    all_groups_ready = group_profile.amax(dim=1)
    request_done = torch.maximum(profile[..., 7], profile[..., 9])
    all_requests_done = request_done.amax(dim=1)
    row: dict[str, float | int | str] = {
        "mode": mode,
        "workers": workers,
        "input_pattern": input_pattern,
        "union_topology": workload.union_topology,
        "address_layout": workload.address_layout,
        "token_layout": workload.token_layout,
        "slot_layout": workload.slot_layout,
        "union_unique_p50": workload.union_unique_p50,
        "union_hit_p50": workload.union_hit_p50,
        "union_miss_p50": workload.union_miss_p50,
        "producer_order": producer_order,
        "topk_storage": "swapped",
        "topk_order": (
            "sorted_token" if lookup_algorithm == "sorted_merge_neon"
            else "native"
        ),
        "topk_producer": (
            "pre_sorted_copy" if lookup_algorithm == "sorted_merge_neon"
            else "native_li" if workload.case is not None else "static_copy"
        ),
        "lookup_algorithm": lookup_algorithm,
        "lookup_prefetch_distance": lookup_prefetch_distance,
        "cpu_stride": args.cpu_stride,
        "misses": args.misses,
        "candidate_length": args.candidate_length,
        "warmup": args.warmup,
        "iterations": args.iterations,
    }
    row.update({
        f"build_{name}": int(value)
        for name, value in runtime.build_config().items()
    })
    add_percentiles(row, "epoch_poll_to_publish", all_groups_ready - first_poll)
    add_percentiles(
        row, "epoch_topk_ready_to_publish", all_groups_ready - first_ready
    )
    add_percentiles(
        row, "epoch_topk_ready_to_done", all_requests_done - first_ready
    )
    add_percentiles(
        row, "generation_observed_span",
        profile[..., 0].amax(dim=1) - profile[..., 0].amin(dim=1),
    )
    add_percentiles(
        row, "topk_ready_span",
        profile[..., 1].amax(dim=1) - profile[..., 1].amin(dim=1),
    )
    add_percentiles(row, "topk_poll", profile[..., 1] - profile[..., 0])
    add_percentiles(row, "classify_union", profile[..., 2] - profile[..., 1])
    add_percentiles(row, "critical_wall", profile[..., 5] - profile[..., 1])
    critical_cpu = profile[..., 13] - profile[..., 12]
    critical_wall = profile[..., 5] - profile[..., 1]
    add_percentiles(row, "critical_thread_cpu", critical_cpu)
    add_percentiles(
        row, "critical_descheduled",
        torch.clamp(critical_wall - critical_cpu, min=0),
    )
    add_percentiles(
        row, "mapped_output_flush", profile[..., 15] - profile[..., 14]
    )
    add_percentiles(row, "state_commit", profile[..., 7] - profile[..., 6])
    add_percentiles(row, "ready_publish", profile[..., 9] - profile[..., 8])
    add_percentiles(
        row, "request_ready_to_done", request_done - profile[..., 1]
    )
    if active_groups == 2:
        add_percentiles(
            row, "group_ready_skew", group_profile[:, 1] - group_profile[:, 0]
        )
    return row


def print_row(row: dict[str, float | int | str]) -> None:
    fields = (
        "mode", "workers", "input_pattern", "producer_order",
        "union_topology", "address_layout", "token_layout", "slot_layout",
        "union_unique_p50",
        "union_hit_p50", "union_miss_p50",
        "topk_storage", "topk_order", "topk_producer",
        "lookup_algorithm", "lookup_prefetch_distance",
        "cpu_stride",
        "epoch_poll_to_publish_p50_us",
        "epoch_poll_to_publish_p90_us",
        "epoch_topk_ready_to_publish_p50_us",
        "epoch_topk_ready_to_done_p50_us",
        "generation_observed_span_p50_us", "topk_ready_span_p50_us",
        "topk_poll_p50_us", "classify_union_p50_us",
        "critical_wall_p50_us", "critical_thread_cpu_p50_us",
        "critical_descheduled_p50_us", "mapped_output_flush_p50_us",
        "state_commit_p50_us", "ready_publish_p50_us",
        "request_ready_to_done_p50_us",
        "group_ready_skew_p50_us",
        "build_skip_source_ids", "build_compact_attention",
        "build_nontemporal_output", "build_stream_attention",
    )
    values = " ".join(
        f"{name}={row[name]:.3f}"
        if isinstance(row.get(name), float) else f"{name}={row.get(name, 'n/a')}"
        for name in fields
    )
    print(f"CPU_DU_PRODUCTION_AB {values}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modes", type=name_list,
        default=tuple(MODES),
        help="逗号分隔：full,comm_only,kernel_local,kernel_swapped_no_commit",
    )
    parser.add_argument("--workers", type=int_list, default=(1, 32))
    parser.add_argument(
        "--input-patterns", type=name_list, default=("real_random",),
        help="逗号分隔的INPUT_PATTERNS模式。",
    )
    parser.add_argument(
        "--input-pattern", choices=(*INPUT_PATTERNS, *INPUT_PATTERN_ALIASES),
        help="兼容旧命令的单模式入口；real_li=real_random，"
             "synthetic=synthetic_compact。",
    )
    parser.add_argument(
        "--producer-orders", type=name_list, default=PRODUCER_ORDERS,
        help="逗号分隔：topk_then_generation,generation_then_topk。",
    )
    parser.add_argument("--misses", type=int, default=100)
    parser.add_argument("--candidate-length", type=int, default=131072)
    parser.add_argument("--heads", type=int, choices=(32, 64), default=32)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--first-cpu", type=int, default=-1)
    parser.add_argument(
        "--cpu-stride", type=int, default=1,
        help="绑核步长；first-cpu<0时不生效，实验SMT规避可设为2。",
    )
    parser.add_argument("--main-cpu", type=int, default=-1)
    parser.add_argument("--state-commit-mode", type=int, default=1)
    parser.add_argument("--commit-prefetch-distance", type=int, default=8)
    parser.add_argument(
        "--lookup-algorithms", type=name_list, default=("dense",),
        help="逗号分隔：dense,slot_scalar,slot_neon,sort_merge,"
             "sorted_merge_neon。后者要求每路TopK按token升序。",
    )
    parser.add_argument(
        "--lookup-prefetch-distances", type=int_list, default=(0, 16),
        help="逗号分隔的state[token]软件预取距离，例如0,8,16,32。",
    )
    parser.add_argument("--timeout-ms", type=int, default=5000)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.input_pattern:
        args.input_patterns = (args.input_pattern,)
    args.input_patterns = tuple(
        INPUT_PATTERN_ALIASES.get(name, name) for name in args.input_patterns
    )
    if any(mode not in MODES for mode in args.modes):
        parser.error("--modes包含未知模式")
    if any(worker < 1 or worker > BATCH for worker in args.workers):
        parser.error("--workers必须位于[1,32]")
    if args.cpu_stride < 1:
        parser.error("--cpu-stride必须为正数")
    if any(order not in PRODUCER_ORDERS for order in args.producer_orders):
        parser.error("--producer-orders包含未知顺序")
    if not 0 <= args.misses <= TOPK:
        parser.error("--misses必须位于[0,2048]")
    if args.candidate_length < CACHE_BUDGET + args.misses:
        parser.error("--candidate-length不足以容纳miss token")
    if any(name not in INPUT_PATTERNS for name in args.input_patterns):
        parser.error("--input-patterns包含未知模式")
    if not args.input_patterns:
        parser.error("--input-patterns不能为空")
    if any(name.startswith("real_") for name in args.input_patterns) \
            and args.candidate_length % 128:
        parser.error("real topology要求--candidate-length是128的倍数")
    if not args.lookup_prefetch_distances or any(
        distance < 0 or distance > TOPK
        for distance in args.lookup_prefetch_distances
    ):
        parser.error("--lookup-prefetch-distances必须位于[0,2048]")
    if any(name not in LOOKUP_ALGORITHMS for name in args.lookup_algorithms):
        parser.error("--lookup-algorithms包含未知模式")
    if not args.lookup_algorithms:
        parser.error("--lookup-algorithms不能为空")
    if args.warmup < 0 or args.iterations < 1:
        parser.error("warmup必须非负且iterations必须为正")
    return args


def main() -> None:
    args = parse_args()
    print(
        "REPRODUCE_COMMAND "
        + shlex.join([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]),
        flush=True,
    )
    if args.main_cpu >= 0:
        os.sched_setaffinity(0, {args.main_cpu})
    torch.set_num_threads(1)
    device = torch.device("npu:0")
    torch_npu.npu.set_device(device)
    workloads = make_workloads(args, device)
    rows = []
    for input_pattern in args.input_patterns:
        for producer_order in args.producer_orders:
            for mode in args.modes:
                for workers in args.workers:
                    algorithms = (
                        ("dense",) if mode == "comm_only"
                        else args.lookup_algorithms
                    )
                    for algorithm in algorithms:
                        distances = (
                            args.lookup_prefetch_distances
                            if algorithm == "dense" else (0,)
                        )
                        for distance in distances:
                            row = run_case(
                                args, device, mode, workers, producer_order,
                                algorithm, distance, input_pattern,
                                workloads[input_pattern],
                            )
                            rows.append(row)
                            print_row(row)
                            gc.collect()
                            torch.npu.empty_cache()
    print("CPU_DU_PRODUCTION_AB_SUMMARY", flush=True)
    for row in rows:
        print_row(row)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = sorted({key for row in rows for key in row})
        with args.csv.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
