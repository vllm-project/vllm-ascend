#!/usr/bin/env python3
"""固定 656B、A5 C8 LIDU/隐式 DBA CPU DU、MTP3 Remote Offload 工作负载。

脚本不使用 NPU Event 计时。它只做预热、执行固定次数的算子链并同步，性能数据
不由本脚本或功能矩阵统计。
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch_npu


ROOT = Path(__file__).resolve().parents[1]
TOPK = 2048
BLOCK_SIZE = 128
PACKED_BYTES = 656
UNION_CAP = 16384
C8_UNION_CAP = 8192
QUERY_COUNT = 4  # MTP3：root + 3 个 draft。
# 四路 Top-2048 union 最坏为 8192；缓存预算必须覆盖完整 union。
CACHE_TOKENS = 8192
DENSE_TAIL = 256
RAW_POOL_BLOCK_BYTES = 128 * (1024 + 128)
IO_UBATCH_REQUESTS = 16
COMPLETION_STRIDE = 64
COMPLETION_DEBUG_MAGIC = 0x434F4D504C455445

MODES = (
    "no_offload",
    "lidu_aicpu_poll_aiv",
    "lidu_aicpu_defer_aiv_poll",
    "li_cpu_du_implicit_dba",
)
AICPU_SOURCE_MODES = {"swapped": 0, "synthetic": 1, "sdma": 2}
SYNTHETIC_PREPARE_PROFILE_V1 = 0x53594E5052455031


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument(
        "--execution", choices=("eager", "graphex"), default="eager",
        help=(
            "执行方式；eager与graphex共享同一双流/双BS16流水，"
            "仅后者做capture/replay。"
        ),
    )
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--device-eid", required=True)
    parser.add_argument("--device-phy-id", type=int, default=0)
    parser.add_argument("--pool-ip", required=True)
    parser.add_argument("--control-port", type=int, default=19090)
    parser.add_argument("--lanes", type=int, default=1)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--candidate-seqlen", type=int, default=131072)
    parser.add_argument("--misses-per-request", type=int, choices=(100, 200), required=True)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument(
        "--moe-us", type=int, default=800,
        help="每层 SFA 后由全 AIV delay 算子模拟的 MoE 窗口。",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--cpu-du-threads", type=int, default=0,
        help="隐式 DBA 固定使用 32 线程；0 和 32 等价。",
    )
    parser.add_argument(
        "--cpu-du-first-cpu", type=int, default=-1,
        help=">=0 时从该CPU开始绑定常驻线程。",
    )
    parser.add_argument(
        "--cpu-du-cpu-stride", type=int, default=1,
        help="CPU DU绑核步长；逻辑核相邻为SMT sibling时可设为2。",
    )
    parser.add_argument(
        "--aicpu-source-mode", choices=tuple(AICPU_SOURCE_MODES),
        default="swapped",
        help=(
            "AICPU组包读取source的方式；synthetic完全跳过swapped source且"
            "不检查数据正确性，sdma先把整个BS16 source view搬到本地staging。"
        ),
    )
    parser.add_argument(
        "--cpu-du-state-commit-mode",
        choices=("before_publish", "after_publish", "skip"),
        default="after_publish",
        help=(
            "CPU DU state 提交诊断：基线在 publish 前提交、移到 publish 后，"
            "或跳过提交（skip 仅用于性能上界诊断）。"
        ),
    )
    parser.add_argument(
        "--cpu-du-commit-prefetch-distance",
        type=int,
        default=8,
        help="CPU-local state commit的预取距离；0关闭预取。",
    )
    parser.add_argument(
        "--cpu-du-lookup-prefetch-distance",
        type=int,
        default=0,
        help="classify循环中state[topk]读预取距离；0关闭。",
    )
    parser.add_argument(
        "--cpu-du-lookup-algorithm",
        choices=("dense", "sort_merge", "sorted_merge_neon"),
        default="sorted_merge_neon",
        help=(
            "CPU DU hit lookup；隐式DBA默认消费LIS有序TopK并走NEON四路归并，"
            "dense/sort_merge仅保留作A/B诊断。"
        ),
    )
    parser.add_argument(
        "--cpu-du-mstx", action="store_true",
        help=(
            "由CPU DU group 0的worker 0～15生成完整阶段mstx range；"
            "配合msprof --msproftx=on使用。"
        ),
    )
    parser.add_argument(
        "--aicpu-completion-mode",
        choices=("aicpu", "aiv"),
        default="aicpu",
        help=(
            "隐式DBA下completion的等待者；aiv表示AICPU仅完成本地"
            "submit/synchronize，由Scatter轮询远端completion。"
        ),
    )
    parser.add_argument(
        "--dump-graph", action="store_true",
        help="打印 GraphEx 接收的 FX 图和首次 capture/执行边界。",
    )
    parser.add_argument(
        "--debug-completion", action="store_true",
        help="单步打印 Graph Hcomm generation/completion 地址和值。",
    )
    return parser.parse_args()


def load_dependencies():
    sys.path.insert(0, str(ROOT / "torch_extension"))
    try:
        import kvcache_scatter_copy_custom_ops as remote_ops
        from test_fused_li_manage_mtp_c8 import make_case
    except ImportError as error:
        raise RuntimeError(
            "无法加载 Remote Offload 依赖；请先使用 "
            "ENABLE_C8_MTP_OPS=1 编译当前仓库"
        ) from error
    return remote_ops, make_case


def make_attention_slots(
    device: torch.device, batch: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = batch * QUERY_COUNT
    width = TOPK + DENSE_TAIL + QUERY_COUNT
    slots = torch.full((rows, 1, width), -1, dtype=torch.int32, device=device)
    for request in range(batch):
        for query in range(QUERY_COUNT):
            row = request * QUERY_COUNT + query
            slots[row, 0, TOPK : TOPK + DENSE_TAIL] = torch.arange(
                CACHE_TOKENS,
                CACHE_TOKENS + DENSE_TAIL,
                dtype=torch.int32,
                device=device,
            )
            slots[
                row,
                0,
                TOPK + DENSE_TAIL : TOPK + DENSE_TAIL + query + 1,
            ] = torch.arange(
                CACHE_TOKENS + DENSE_TAIL,
                CACHE_TOKENS + DENSE_TAIL + query + 1,
                dtype=torch.int32,
                device=device,
            )
    actual_q = torch.arange(
        QUERY_COUNT,
        rows + 1,
        QUERY_COUNT,
        dtype=torch.int32,
        device=device,
    )
    resident = torch.full(
        (batch,), CACHE_TOKENS + DENSE_TAIL + QUERY_COUNT,
        dtype=torch.int32, device=device,
    )
    return slots, actual_q, resident


def make_hbm_table(device: torch.device, batch: int) -> tuple[torch.Tensor, int]:
    blocks_per_request = math.ceil(
        (CACHE_TOKENS + DENSE_TAIL + QUERY_COUNT) / BLOCK_SIZE
    )
    table = torch.arange(
        batch * blocks_per_request, dtype=torch.int32
    ).reshape(batch, blocks_per_request).to(device)
    return table, batch * blocks_per_request


def make_remote_table(
    device: torch.device, pool_gva: int, pool_bytes: int,
    batch: int, candidate_seqlen: int, block_shift: int = 0,
) -> torch.Tensor:
    blocks = candidate_seqlen // BLOCK_SIZE
    available = pool_bytes // RAW_POOL_BLOCK_BYTES
    if available < blocks:
        raise RuntimeError(
            f"远端池只有 {available} blocks，128K 候选至少需要 {blocks} blocks"
        )
    addresses = pool_gva + torch.arange(blocks, dtype=torch.int64) * RAW_POOL_BLOCK_BYTES
    if block_shift:
        addresses = torch.roll(addresses, shifts=block_shift)
    return addresses.to(torch.uint64).repeat(batch, 1).contiguous().to(device)


def initial_cpu_states(case, batch: int) -> torch.Tensor:
    pool = case.initial_pool.cpu()
    entries = case.req_entries_cpu.tolist()
    states = torch.stack(
        [pool[int(entries[row])].clone() for row in range(batch)]
    ).contiguous()
    # CPU DU 的空槽 ABI 固定使用 -1。
    states[states < 0] = -1
    return states


def empty_swapped_int32(shape, device: torch.device) -> torch.Tensor:
    allocator = getattr(torch_npu, "empty_with_swapped_memory", None)
    if allocator is None:
        raise RuntimeError(
            "li_cpu_du_implicit_dba 要求 torch_npu.empty_with_swapped_memory"
        )
    return allocator(shape, dtype=torch.int32, device=device)


def empty_swapped_int64(shape, device: torch.device) -> torch.Tensor:
    allocator = getattr(torch_npu, "empty_with_swapped_memory", None)
    if allocator is None:
        raise RuntimeError("GraphEx 原型要求 torch_npu.empty_with_swapped_memory")
    return allocator(shape, dtype=torch.int64, device=device)


def add_ns_percentiles(
    output: dict[str, float], name: str, values: torch.Tensor
) -> None:
    samples = values.reshape(-1).to(torch.float64) / 1000.0
    output[f"{name}_p50_us"] = float(samples.median().item())
    output[f"{name}_p90_us"] = float(
        torch.quantile(samples, 0.9).item()
    )


def summarize_cpu_du_profile(
    request_profile: torch.Tensor,
    group_profile: torch.Tensor,
    warmup: int,
) -> dict[str, float]:
    """汇总CPU DU内部时延；所有绝对时间戳均来自Host steady clock。"""
    if request_profile.dim() == 3:
        request_profile = request_profile.unsqueeze(1)
        group_profile = group_profile.unsqueeze(1)
    measured = request_profile[warmup:]
    measured_groups = group_profile[warmup:]
    result: dict[str, float] = {}
    for name, begin, end in (
        ("cpu_topk_poll_wait", 0, 1),
        ("cpu_du_classify_union", 1, 2),
        ("cpu_du_victim_select", 2, 3),
        ("cpu_du_legacy_metadata", 3, 4),
        ("cpu_du_mapped_output_flush", 14, 15),
        ("cpu_du_union_hcomm_metadata", 15, 5),
        ("cpu_du_state_commit", 6, 7),
        ("cpu_du_publish", 8, 9),
        ("cpu_du_critical", 1, 5),
        ("cpu_du_request", 1, 7),
        ("cpu_du_ready_publish", 1, 9),
    ):
        add_ns_percentiles(
            result, name, measured[..., end] - measured[..., begin]
        )

    critical_wall = measured[..., 5] - measured[..., 1]
    critical_cpu = measured[..., 13] - measured[..., 12]
    commit_wall = measured[..., 7] - measured[..., 6]
    commit_cpu = measured[..., 11] - measured[..., 10]
    add_ns_percentiles(result, "cpu_du_critical_thread_cpu", critical_cpu)
    add_ns_percentiles(
        result, "cpu_du_critical_descheduled",
        torch.clamp(critical_wall - critical_cpu, min=0),
    )
    add_ns_percentiles(result, "cpu_du_state_commit_thread_cpu", commit_cpu)
    add_ns_percentiles(
        result, "cpu_du_state_commit_descheduled",
        torch.clamp(commit_wall - commit_cpu, min=0),
    )
    for worker in (0, IO_UBATCH_REQUESTS - 1):
        row = measured[..., worker, :]
        for name, begin, end in (
            ("classify_union", 1, 2),
            ("victim_select", 2, 3),
            ("legacy_metadata", 3, 4),
            ("mapped_output_flush", 14, 15),
            ("union_hcomm_metadata", 15, 5),
            ("critical", 1, 5),
            ("publish", 8, 9),
            ("state_commit", 6, 7),
        ):
            add_ns_percentiles(
                result, f"cpu_du_worker{worker}_{name}",
                row[..., end] - row[..., begin],
            )
        add_ns_percentiles(
            result, f"cpu_du_worker{worker}_li_ready_to_done",
            torch.maximum(row[..., 7], row[..., 9]) - row[..., 1],
        )
        worker_critical_wall = row[..., 5] - row[..., 1]
        worker_critical_cpu = row[..., 13] - row[..., 12]
        add_ns_percentiles(
            result, f"cpu_du_worker{worker}_critical_thread_cpu",
            worker_critical_cpu,
        )
        add_ns_percentiles(
            result, f"cpu_du_worker{worker}_critical_descheduled",
            torch.clamp(worker_critical_wall - worker_critical_cpu, min=0),
        )
        worker_commit_wall = row[..., 7] - row[..., 6]
        worker_commit_cpu = row[..., 11] - row[..., 10]
        add_ns_percentiles(
            result, f"cpu_du_worker{worker}_state_commit_thread_cpu",
            worker_commit_cpu,
        )
        add_ns_percentiles(
            result, f"cpu_du_worker{worker}_state_commit_descheduled",
            torch.clamp(worker_commit_wall - worker_commit_cpu, min=0),
        )
    commit_ratio = torch.where(
        commit_wall > 0,
        commit_cpu.to(torch.float64) * 100.0 / commit_wall.to(torch.float64),
        torch.zeros_like(commit_wall, dtype=torch.float64),
    ).reshape(-1)
    result["cpu_du_state_commit_cpu_ratio_p50_pct"] = float(
        commit_ratio.median().item()
    )
    result["cpu_du_state_commit_cpu_ratio_p90_pct"] = float(
        torch.quantile(commit_ratio, 0.9).item()
    )

    request_done = measured[..., 7] - measured[..., 1]
    publish_done = measured[..., 9] - measured[..., 1]
    add_ns_percentiles(
        result, "cpu_du_request_with_publish",
        torch.maximum(measured[..., 7], measured[..., 9]) - measured[..., 1],
    )
    add_ns_percentiles(
        result, "cpu_du_generation_max", request_done.max(dim=-1).values
    )
    add_ns_percentiles(
        result, "cpu_du_ready_generation_max", publish_done.max(dim=-1).values
    )

    all_group_values: dict[str, list[torch.Tensor]] = {
        "cpu_du_generation_observed_span": [],
        "cpu_du_topk_ready_span": [],
        "cpu_du_group_pipeline": [],
        "cpu_du_group_exposed_tail": [],
    }
    all_parallelism: list[torch.Tensor] = []
    for group in range(2):
        begin = group * IO_UBATCH_REQUESTS
        end = begin + IO_UBATCH_REQUESTS
        rows = measured[..., begin:end, :]
        ready = measured_groups[..., group]
        poll_first = rows[..., 0].min(dim=-1).values
        poll_last = rows[..., 0].max(dim=-1).values
        topk_first = rows[..., 1].min(dim=-1).values
        topk_last = rows[..., 1].max(dim=-1).values
        group_values = {
            "cpu_du_generation_observed_span": poll_last - poll_first,
            "cpu_du_topk_ready_span": topk_last - topk_first,
            "cpu_du_group_pipeline": ready - topk_first,
            "cpu_du_group_exposed_tail": ready - topk_last,
        }
        group_wall = torch.clamp(ready - topk_first, min=1)
        group_cpu = (rows[..., 13] - rows[..., 12]).sum(dim=-1)
        parallelism = group_cpu.to(torch.float64) / group_wall.to(torch.float64)
        for name, values in group_values.items():
            add_ns_percentiles(result, f"{name}_group{group}", values)
            all_group_values[name].append(values)
        parallel_samples = parallelism.reshape(-1)
        result[f"cpu_du_group_parallelism_group{group}_p50"] = float(
            parallel_samples.median().item()
        )
        result[f"cpu_du_group_parallelism_group{group}_p90"] = float(
            torch.quantile(parallel_samples, 0.9).item()
        )
        all_parallelism.append(parallelism)
        add_ns_percentiles(
            result, f"cpu_du_group{group}_max",
            request_done[..., begin:end].max(dim=-1).values,
        )
        add_ns_percentiles(
            result, f"cpu_du_ready_group{group}_max",
            publish_done[..., begin:end].max(dim=-1).values,
        )
    for name, values in all_group_values.items():
        add_ns_percentiles(result, name, torch.stack(values, dim=-1))
    parallel_samples = torch.stack(all_parallelism, dim=-1).reshape(-1)
    result["cpu_du_group_parallelism_p50"] = float(
        parallel_samples.median().item()
    )
    result["cpu_du_group_parallelism_p90"] = float(
        torch.quantile(parallel_samples, 0.9).item()
    )
    add_ns_percentiles(
        result, "io_group1_minus_group0_ready",
        measured_groups[..., 1] - measured_groups[..., 0],
    )
    return result


def summarize_aicpu_profile(
    records: torch.Tensor, prefix: str = "aicpu",
    prepare_detail: bool = False,
) -> dict[str, float]:
    """汇总同一批已按generation排序的AICPU profile记录。"""
    result: dict[str, float] = {
        f"{prefix}_profile_samples": float(records.size(0))
    }
    for name, column in (
        ("ready_wait", 7),
        ("prepare", 8),
        ("submit", 9),
        ("synchronize", 10),
        ("completion_wait", 11),
        ("total", 13),
    ):
        add_ns_percentiles(result, f"{prefix}_{name}", records[:, column])
    if prepare_detail:
        observed_markers = sorted({int(value) for value in records[:, 2].tolist()})
        if observed_markers != [SYNTHETIC_PREPARE_PROFILE_V1]:
            observed = ",".join(f"0x{value:x}" for value in observed_markers)
            raise RuntimeError(
                "synthetic AICPU prepare profile版本不匹配："
                f"expected=0x{SYNTHETIC_PREPARE_PROFILE_V1:x} "
                f"observed=[{observed}]；当前进程仍在加载旧libccl_kernel.so"
            )
        stages = (
            ("prepare_validate_count", 3),
            ("prepare_source_setup", 4),
            ("prepare_entry_fill_first_half", 5),
            ("prepare_entry_fill_second_half", 6),
            ("prepare_completion_arm_cache", 14),
            ("prepare_command_finalize", 15),
        )
        for name, column in stages:
            add_ns_percentiles(result, f"{prefix}_{name}", records[:, column])
        detail_sum = sum(
            (records[:, column].to(torch.int64) for _, column in stages),
            torch.zeros(records.size(0), dtype=torch.int64),
        )
        add_ns_percentiles(
            result, f"{prefix}_prepare_detail_sum", detail_sum
        )
        add_ns_percentiles(
            result, f"{prefix}_prepare_detail_residual",
            records[:, 8].to(torch.int64) - detail_sum,
        )
    return result


def run_graph_equivalent(
    args, remote_ops, make_mtp_case, device: torch.device
) -> None:
    if args.mode not in ("no_offload", "li_cpu_du_implicit_dba"):
        raise ValueError("Graph 等价流水当前只支持 no_offload/隐式 DBA")
    if args.bs != 32 or args.layers <= 0 or args.moe_us < 0:
        raise ValueError("Graph 等价流水固定 bs=32，且 layers 必须为正数")

    use_cpu_du = args.mode == "li_cpu_du_implicit_dba"
    graph_capture = args.execution == "graphex"
    runtime_handle = int(args.debug_completion) | (
        AICPU_SOURCE_MODES[args.aicpu_source_mode] << 1
    )
    run_count = args.warmup + args.iterations
    misses = args.misses_per_request if use_cpu_du else 0
    cases = [
        make_mtp_case(
            device=device,
            batch=args.bs,
            heads=args.heads,
            source_len=args.candidate_seqlen,
            query_counts=[QUERY_COUNT] * args.bs,
            budgets=[CACHE_TOKENS] * args.bs,
            miss_range=(misses, misses),
            pool_extra=7,
            seed=args.seed + parity,
        )
        for parity in range(2)
    ]
    attention_templates = []
    actual_q = None
    resident = None
    for case in cases:
        attention_template, actual_q, resident = make_attention_slots(
            device, args.bs
        )
        if not use_cpu_du:
            state = initial_cpu_states(case, args.bs)
            native = case.native_topk.cpu().view(args.bs, QUERY_COUNT, TOPK)
            slots = torch.gather(
                state.unsqueeze(1).expand(-1, QUERY_COUNT, -1),
                2,
                native.to(torch.long),
            ).reshape(args.bs * QUERY_COUNT, TOPK)
            attention_template[:, 0, :TOPK].copy_(slots.to(device))
        attention_templates.append(attention_template)
    assert actual_q is not None and resident is not None

    base_hbm_table, hbm_blocks_per_parity = make_hbm_table(device, args.bs)
    hbm_tables = [
        base_hbm_table + parity * hbm_blocks_per_parity
        for parity in range(2)
    ]
    hbm_blocks = hbm_blocks_per_parity * 2
    packed_hbm = torch.zeros(
        (hbm_blocks, BLOCK_SIZE, 1, PACKED_BYTES),
        dtype=torch.int8,
        device=device,
    )
    if cases[0].query.data_ptr() == cases[1].query.data_ptr():
        raise RuntimeError("GraphEx parity query没有隔离")
    attention_query = torch.empty(
        (args.bs * QUERY_COUNT, args.heads, 576),
        dtype=torch.bfloat16,
        device=device,
    ).uniform_(-0.5, 0.5)
    shape_prefix = (2, args.layers)
    def graph_int32(shape) -> torch.Tensor:
        if use_cpu_du:
            return empty_swapped_int32(shape, device)
        return torch.empty(shape, dtype=torch.int32, device=device)

    topk_ring = graph_int32(
        (*shape_prefix, args.bs * QUERY_COUNT, 1, TOPK)
    )
    source_ids = graph_int32(
        (*shape_prefix, args.bs * QUERY_COUNT, TOPK)
    )
    attention_slots = graph_int32(
        (*shape_prefix, *attention_templates[0].shape)
    )
    for parity in range(2):
        attention_slots[parity].copy_(
            attention_templates[parity].expand(
                args.layers, *attention_templates[parity].shape
            )
        )
    query_miss_counts = graph_int32(
        (*shape_prefix, args.bs * QUERY_COUNT)
    )
    hcomm_sources = graph_int32(
        (*shape_prefix, args.bs, 1, UNION_CAP)
    )
    hcomm_destinations = graph_int32(hcomm_sources.shape)
    hcomm_counts = graph_int32((*shape_prefix, args.bs))
    union_shape = (*shape_prefix, args.bs, C8_UNION_CAP)
    evicted = graph_int32(union_shape)
    union_miss_masks = graph_int32(union_shape)
    union_hit_ids = graph_int32(union_shape)
    union_hit_slots = graph_int32(union_shape)
    union_hit_refs = graph_int32(union_shape)
    union_hit_masks = graph_int32(union_shape)
    union_hit_counts = graph_int32((*shape_prefix, args.bs))
    generations = (
        empty_swapped_int64((*shape_prefix, 2), device)
        if use_cpu_du else
        torch.empty((*shape_prefix, 2), dtype=torch.int64, device=device)
    )
    ready_generations = (
        empty_swapped_int64((*shape_prefix, 2), device)
        if use_cpu_du else
        torch.empty((*shape_prefix, 2), dtype=torch.int64, device=device)
    )
    io_tickets = [
        [torch.empty((1,), dtype=torch.int64, device=device) for _ in range(2)]
        for _ in range(2)
    ]
    delay_tickets = [
        torch.empty((1,), dtype=torch.int64, device=device)
        for _ in range(2)
    ]
    topk_ring.fill_(-1)
    generations.zero_()
    ready_generations.zero_()
    for parity_tickets in io_tickets:
        for value in parity_tickets:
            value.zero_()
    for value in delay_tickets:
        value.zero_()

    states = None
    runtime = None
    channel = None
    staging = torch.empty((1, PACKED_BYTES), dtype=torch.uint8, device=device)
    remote_tables = [
        torch.empty(
            (args.bs, args.candidate_seqlen // BLOCK_SIZE),
            dtype=torch.uint64,
            device=device,
        )
        for _ in range(2)
    ]
    completions: list[list[list[torch.Tensor]]] = []
    staging_groups = [staging] * 4
    generation_schedule = torch.zeros(
        (run_count, args.layers, 2), dtype=torch.int64
    )

    if use_cpu_du:
        channel = remote_ops.npu_hcomm_kvcache_pool_connect_raw_packed(
            args.device_eid,
            args.device_phy_id,
            args.pool_ip,
            args.control_port,
            packed_hbm,
            1,
            100,
            args.aicpu_completion_mode == "aiv",
            0,
            0,
        )
        _, _, pool_gva, pool_bytes = (
            remote_ops.npu_hcomm_kvcache_pool_get_raw_context(channel)
        )
        remote_tables = [
            make_remote_table(
                device,
                int(pool_gva),
                int(pool_bytes),
                args.bs,
                args.candidate_seqlen,
                parity * 17,
            )
            for parity in range(2)
        ]
        staging_all = remote_ops.npu_hcomm_kvcache_pool_get_staging(channel)
        staging_group_bytes = IO_UBATCH_REQUESTS * misses * PACKED_BYTES
        staging_stride = math.ceil(
            staging_group_bytes / RAW_POOL_BLOCK_BYTES
        ) * RAW_POOL_BLOCK_BYTES
        if 4 * staging_stride > staging_all.numel():
            raise RuntimeError("注册的 staging 空间不足以隔离两个 parity")
        staging_groups = [
            staging_all.narrow(
                0, region * staging_stride, staging_group_bytes
            ).view(-1, PACKED_BYTES)
            for region in range(4)
        ]
        base_generation, command_slots = (
            remote_ops.npu_hcomm_kvcache_pool_reserve_graph_generations(
                channel, run_count * args.layers * 8
            )
        )
        if command_slots < 4:
            raise RuntimeError("Graph Hcomm至少需要4个command/completion slots")
        for step in range(run_count):
            parity = step & 1
            for layer in range(args.layers):
                for group in range(2):
                    slot = parity * 2 + group
                    generation_schedule[step, layer, group] = (
                        base_generation
                        + (step * args.layers + layer) * command_slots
                        + slot + 1
                    )
        completions = [
            [
                [
                    remote_ops.npu_hcomm_kvcache_pool_get_completion_slot(
                        channel,
                        parity * 2 + group,
                    )
                    for group in range(2)
                ]
                for layer in range(args.layers)
            ]
            for parity in range(2)
        ]
        if len({value.data_ptr() for value in staging_groups}) != 4:
            raise RuntimeError("GraphEx四个staging region没有隔离")
        if len({
            completions[parity][0][group].data_ptr()
            for parity in range(2) for group in range(2)
        }) != 4:
            raise RuntimeError("GraphEx四个completion slot没有隔离")
        if args.debug_completion:
            hcomm_counts.zero_()
            raw_debug = (
                remote_ops.npu_hcomm_kvcache_pool_get_raw_debug_context(
                    channel
                )
            )
            (
                staging_ptr,
                staging_gva,
                staging_bytes,
                control_ptr,
                control_gva,
                command_gva,
                command_slot_bytes,
                command_slots,
                next_generation,
            ) = map(int, raw_debug)
            slot_rows = []
            for layer in range(args.layers):
                for group in range(2):
                    completion = completions[0][layer][group]
                    completion.zero_()
                    completion[16:24].view(torch.int64).fill_(
                        COMPLETION_DEBUG_MAGIC
                    )
                    generation = int(generation_schedule[0, layer, group])
                    slot = (generation - 1) % command_slots
                    slot_rows.append({
                        "layer": layer,
                        "group": group,
                        "generation": generation,
                        "slot": slot,
                        "completion_ptr": int(completion.data_ptr()),
                        "expected_ptr": (
                            control_ptr + command_slot_bytes
                            + slot * COMPLETION_STRIDE
                        ),
                        "expected_gva": (
                            control_gva + command_slot_bytes
                            + slot * COMPLETION_STRIDE
                        ),
                    })
            torch_npu.npu.synchronize()
            print(
                "REMOTE_OFFLOAD_COMPLETION_LAYOUT "
                + json.dumps({
                    "staging_ptr": staging_ptr,
                    "staging_gva": staging_gva,
                    "staging_bytes": staging_bytes,
                    "staging_regions": [
                        {
                            "region": region,
                            "ptr": int(staging_groups[region].data_ptr()),
                            "gva": staging_gva + region * staging_stride,
                            "bytes": staging_group_bytes,
                        }
                        for region in range(4)
                    ],
                    "control_ptr": control_ptr,
                    "control_gva": control_gva,
                    "command_gva": command_gva,
                    "command_slot_bytes": command_slot_bytes,
                    "command_slots": command_slots,
                    "next_generation": next_generation,
                    "slots": slot_rows,
                }, sort_keys=True),
                flush=True,
            )
        base_states = torch.stack([
            initial_cpu_states(cases[step & 1], args.bs)
            for step in range(run_count)
        ])
        states = base_states.unsqueeze(1).repeat(
            1, args.layers, 1, 1
        ).contiguous()
        runtime = remote_ops.SwappedCpuDuImplicitDbaRuntime(
            first_cpu=args.cpu_du_first_cpu,
            state_commit_mode={
                "before_publish": 0,
                "after_publish": 1,
                "skip": 2,
            }[args.cpu_du_state_commit_mode],
            commit_prefetch_distance=args.cpu_du_commit_prefetch_distance,
            lookup_prefetch_distance=
                args.cpu_du_lookup_prefetch_distance,
            lookup_algorithm={
                "dense": 0, "sort_merge": 4, "sorted_merge_neon": 5,
            }[args.cpu_du_lookup_algorithm],
            cpu_stride=args.cpu_du_cpu_stride,
            enable_mstx=args.cpu_du_mstx,
        )
        runtime.register_graph_pipeline(
            topk_ring=topk_ring,
            initial_states=states,
            cache_budgets=torch.full(
                (args.bs,), CACHE_TOKENS, dtype=torch.int32
            ),
            candidate_lengths=torch.full(
                (args.bs,), args.candidate_seqlen, dtype=torch.int32
            ),
            source_ids=source_ids,
            attention_slots=attention_slots,
            query_miss_counts=query_miss_counts,
            hcomm_sources=hcomm_sources,
            hcomm_destinations=hcomm_destinations,
            hcomm_counts=hcomm_counts,
            evicted_source_ids=evicted,
            union_miss_masks=union_miss_masks,
            union_hit_source_ids=union_hit_ids,
            union_hit_slots=union_hit_slots,
            union_hit_ref_counts=union_hit_refs,
            union_hit_masks=union_hit_masks,
            union_hit_counts=union_hit_counts,
            generations=generations,
            ready_generations=ready_generations,
            total_steps=run_count,
        )

    local_actual_q = torch.arange(
        QUERY_COUNT,
        IO_UBATCH_REQUESTS * QUERY_COUNT + 1,
        QUERY_COUNT,
        dtype=torch.int32,
        device=device,
    )
    sfa_output = torch.empty(
        (*shape_prefix, args.bs * QUERY_COUNT, args.heads, 512),
        dtype=attention_query.dtype,
        device=device,
    )
    sfa_max = torch.empty((*shape_prefix, 1), dtype=torch.float32, device=device)
    sfa_sum = torch.empty_like(sfa_max)

    class GraphStep(torch.nn.Module):
        def __init__(self, parity: int):
            super().__init__()
            self.parity = parity
            self.with_io = use_cpu_du
            self.runtime_handle = runtime_handle
            graph_case = cases[parity]
            buffers = {
                "query": graph_case.query,
                "key": graph_case.key,
                "weights": graph_case.weights,
                "query_scale": graph_case.query_scale,
                "key_scale": graph_case.key_scale,
                "candidate_lens": graph_case.candidate_lens,
                "block_table": graph_case.block_table,
                "local_actual_q": local_actual_q,
                "attention_query": attention_query,
                "packed_hbm": packed_hbm,
                "hbm_table": hbm_tables[parity],
                "remote_table": remote_tables[parity],
                "resident": resident,
                "actual_q": actual_q,
                "topk": topk_ring[parity],
                "attention_slots": attention_slots[parity],
                "hcomm_sources": hcomm_sources[parity],
                "hcomm_destinations": hcomm_destinations[parity],
                "hcomm_counts": hcomm_counts[parity],
                "generations": generations[parity],
                "ready_generations": ready_generations[parity],
                "sfa_output": sfa_output[parity],
                "sfa_max": sfa_max[parity],
                "sfa_sum": sfa_sum[parity],
            }
            for name, value in buffers.items():
                self.register_buffer(name, value)

        def forward(self, io_ticket0, io_ticket1, delay_ticket):
            io_ticket = (io_ticket0, io_ticket1)
            io_stream = torch.npu.Stream() if self.with_io else None
            for layer in range(args.layers):
                pending_scatters = []
                li_groups = range(2) if self.with_io else range(1)
                for group in li_groups:
                    begin = group * IO_UBATCH_REQUESTS if self.with_io else 0
                    request_count = (
                        IO_UBATCH_REQUESTS if self.with_io else args.bs
                    )
                    token_begin = begin * QUERY_COUNT
                    token_count = request_count * QUERY_COUNT
                    li_out = (
                        torch.ops.nanovllm_dsa
                        .quant_lightning_indexer_sorted_out.default
                        if self.with_io else
                        torch.ops.nanovllm_dsa
                        .quant_lightning_indexer_c8_out.default
                    )
                    li_out(
                        self.query.narrow(0, token_begin, token_count),
                        self.key,
                        self.weights.narrow(0, token_begin, token_count),
                        self.query_scale.narrow(0, token_begin, token_count),
                        self.key_scale,
                        self.local_actual_q if self.with_io else self.actual_q,
                        self.candidate_lens.narrow(
                            0, begin, request_count
                        ),
                        self.block_table.narrow(
                            0, begin, request_count
                        ),
                        self.topk[layer].narrow(
                            0, token_begin, token_count
                        ),
                    )
                    if self.with_io:
                        staging_tokens = IO_UBATCH_REQUESTS * misses
                        staging_region = self.parity * 2 + group
                        completion_slot = self.parity * 2 + group
                        with torch.npu.stream(io_stream):
                            begin = group * IO_UBATCH_REQUESTS
                            hbm_view = self.hbm_table.narrow(
                                0, begin, IO_UBATCH_REQUESTS
                            )
                            dst_view = self.hcomm_destinations[layer].narrow(
                                0, begin, IO_UBATCH_REQUESTS
                            )
                            count_view = self.hcomm_counts[layer].narrow(
                                0, begin, IO_UBATCH_REQUESTS
                            )
                            torch.ops.custom.hcomm_kvcache_io_graph_out.default(
                                self.packed_hbm,
                                hbm_view,
                                self.remote_table.narrow(
                                    0, begin, IO_UBATCH_REQUESTS
                                ),
                                self.hcomm_sources[layer].narrow(
                                    0, begin, IO_UBATCH_REQUESTS
                                ),
                                dst_view,
                                count_view,
                                self.ready_generations[
                                    layer, group : group + 1
                                ],
                                self.generations[layer, group : group + 1],
                                io_ticket[group],
                                staging_region,
                                completion_slot,
                                staging_tokens,
                                self.runtime_handle,
                            )
                        pending_scatters.append((
                            hbm_view, dst_view, count_view, group,
                            staging_region, completion_slot, staging_tokens,
                        ))
                if self.with_io:
                    for (hbm_view, dst_view, count_view, group,
                         staging_region, completion_slot,
                         staging_tokens) in pending_scatters:
                        torch.ops.custom.scatter_io_from_staging_c8_graph_out.default(
                            self.packed_hbm.view(torch.uint8).reshape(
                                hbm_blocks, BLOCK_SIZE, PACKED_BYTES
                            ),
                            hbm_view,
                            dst_view,
                            count_view,
                            io_ticket[group],
                            staging_region,
                            completion_slot,
                            staging_tokens,
                            self.runtime_handle,
                        )
                if args.debug_completion:
                    continue
                torch.ops.nanovllm_dsa.sparse_tail_attention_mtp_c8_out.default(
                    self.attention_query,
                    self.packed_hbm.view(torch.float8_e4m3fn),
                    self.attention_slots[layer],
                    self.hbm_table,
                    self.actual_q,
                    self.resident,
                    576 ** -0.5,
                    self.sfa_output[layer],
                    self.sfa_max[layer],
                    self.sfa_sum[layer],
                )
                torch.ops.custom.aiv_delay.default(
                    delay_ticket, args.moe_us
                )
            return (self.sfa_output,)

    def graph_backend(parity: int):
        if not args.dump_graph:
            return "npugraph_ex"
        from torch._dynamo.backends.registry import lookup_backend

        delegate = lookup_backend("npugraph_ex")

        def dump_and_compile(graph_module, example_inputs):
            targets = Counter(
                str(node.target) for node in graph_module.graph.nodes
                if node.op in ("call_function", "call_method", "call_module")
            )
            print(
                f"REMOTE_OFFLOAD_FX_GRAPH_BEGIN parity={parity} "
                f"targets={json.dumps(dict(targets), sort_keys=True)}",
                flush=True,
            )
            print(graph_module.code, flush=True)
            print(
                f"REMOTE_OFFLOAD_FX_GRAPH_END parity={parity}", flush=True
            )
            compiled_graph = delegate(graph_module, example_inputs)
            print(
                f"REMOTE_OFFLOAD_GRAPH_BACKEND_READY parity={parity}",
                flush=True,
            )
            return compiled_graph

        return dump_and_compile

    compiled = (
        [
            torch.compile(
                GraphStep(parity), backend=graph_backend(parity),
                fullgraph=True,
            )
            for parity in range(2)
        ]
        if graph_capture else []
    )
    if graph_capture and use_cpu_du:
        print(
            "REMOTE_OFFLOAD_GRAPH_STREAM_API api=native events=implicit",
            flush=True,
        )
    compute_stream = torch.npu.current_stream(device)
    io_stream = (
        torch.npu.Stream(device=device)
        if use_cpu_du and not graph_capture else None
    )
    reuse_events: list[list[torch.npu.Event | None]] = [
        [None, None], [None, None]
    ]
    retained_events: list[torch.npu.Event] = []

    def eager_step(parity: int):
        graph_case = cases[parity]
        for layer in range(args.layers):
            pending_scatters = []
            for group in (range(2) if use_cpu_du else range(1)):
                begin = group * IO_UBATCH_REQUESTS if use_cpu_du else 0
                request_count = IO_UBATCH_REQUESTS if use_cpu_du else args.bs
                token_begin = begin * QUERY_COUNT
                token_count = request_count * QUERY_COUNT
                li_out = (
                    torch.ops.nanovllm_dsa
                    .quant_lightning_indexer_sorted_out.default
                    if use_cpu_du else
                    torch.ops.nanovllm_dsa
                    .quant_lightning_indexer_c8_out.default
                )
                li_out(
                    graph_case.query.narrow(0, token_begin, token_count),
                    graph_case.key,
                    graph_case.weights.narrow(0, token_begin, token_count),
                    graph_case.query_scale.narrow(
                        0, token_begin, token_count
                    ),
                    graph_case.key_scale,
                    local_actual_q if use_cpu_du else actual_q,
                    graph_case.candidate_lens.narrow(
                        0, begin, request_count
                    ),
                    graph_case.block_table.narrow(
                        0, begin, request_count
                    ),
                    topk_ring[parity, layer].narrow(
                        0, token_begin, token_count
                    ),
                )
                if not use_cpu_du:
                    continue
                assert io_stream is not None
                staging_tokens = IO_UBATCH_REQUESTS * misses
                staging_region = parity * 2 + group
                completion_slot = parity * 2 + group
                hbm_view = hbm_tables[parity].narrow(
                    0, begin, IO_UBATCH_REQUESTS
                )
                dst_view = hcomm_destinations[parity, layer].narrow(
                    0, begin, IO_UBATCH_REQUESTS
                )
                count_view = hcomm_counts[parity, layer].narrow(
                    0, begin, IO_UBATCH_REQUESTS
                )
                io_done = torch.npu.Event()
                with torch.npu.stream(io_stream):
                    previous_scatter = reuse_events[parity][group]
                    if previous_scatter is not None:
                        io_stream.wait_event(previous_scatter)
                    torch.ops.custom.hcomm_kvcache_io_graph_out.default(
                        packed_hbm,
                        hbm_view,
                        remote_tables[parity].narrow(
                            0, begin, IO_UBATCH_REQUESTS
                        ),
                        hcomm_sources[parity, layer].narrow(
                            0, begin, IO_UBATCH_REQUESTS
                        ),
                        dst_view,
                        count_view,
                        ready_generations[
                            parity, layer, group : group + 1
                        ],
                        generations[parity, layer, group : group + 1],
                        io_tickets[parity][group],
                        staging_region,
                        completion_slot,
                        staging_tokens,
                        runtime_handle,
                    )
                    io_done.record()
                pending_scatters.append((
                    hbm_view, dst_view, count_view, io_done, group,
                    staging_region, completion_slot, staging_tokens,
                ))
            for (hbm_view, dst_view, count_view, io_done, group,
                 staging_region, completion_slot,
                 staging_tokens) in pending_scatters:
                compute_stream.wait_event(io_done)
                torch.ops.custom.scatter_io_from_staging_c8_graph_out.default(
                    packed_hbm.view(torch.uint8).reshape(
                        hbm_blocks, BLOCK_SIZE, PACKED_BYTES
                    ),
                    hbm_view,
                    dst_view,
                    count_view,
                    io_tickets[parity][group],
                    staging_region,
                    completion_slot,
                    staging_tokens,
                    0,
                )
                scatter_done = torch.npu.Event()
                scatter_done.record()
                reuse_events[parity][group] = scatter_done
                retained_events.extend((io_done, scatter_done))
            torch.ops.nanovllm_dsa.sparse_tail_attention_mtp_c8_out.default(
                attention_query,
                packed_hbm.view(torch.float8_e4m3fn),
                attention_slots[parity, layer],
                hbm_tables[parity],
                actual_q,
                resident,
                576 ** -0.5,
                sfa_output[parity, layer],
                sfa_max[parity, layer],
                sfa_sum[parity, layer],
            )
            torch.ops.custom.aiv_delay.default(
                delay_tickets[parity], args.moe_us
            )
        return (sfa_output[parity],)

    if args.dump_graph and graph_capture:
        print(
            "REMOTE_OFFLOAD_GRAPH_WRAPPERS_READY capture_started=0", flush=True
        )
    graph_failed = False
    try:
        if runtime is not None:
            runtime.start()
        retained = None
        for step in range(run_count):
            parity = step & 1
            topk_ring[parity].fill_(-1)
            if use_cpu_du:
                generations[parity].copy_(generation_schedule[step])
            if args.debug_completion:
                torch_npu.npu.synchronize()
                print(
                    "REMOTE_OFFLOAD_GENERATION_VALUES "
                    + json.dumps({
                        "step": step,
                        "generation": generations[parity].cpu().tolist(),
                        "ready": ready_generations[parity].cpu().tolist(),
                    }, sort_keys=True),
                    flush=True,
                )
            if args.dump_graph:
                print(
                    f"REMOTE_OFFLOAD_GRAPH_INVOKE_BEGIN step={step} "
                    f"parity={parity}",
                    flush=True,
                )
            retained = (
                compiled[parity](
                    io_tickets[parity][0], io_tickets[parity][1],
                    delay_tickets[parity],
                )
                if graph_capture else eager_step(parity)
            )
            if args.dump_graph:
                print(
                    f"REMOTE_OFFLOAD_GRAPH_INVOKE_RETURNED step={step} "
                    f"parity={parity}",
                    flush=True,
                )
        if args.dump_graph:
            print("REMOTE_OFFLOAD_GRAPH_SYNC_BEGIN", flush=True)
        torch_npu.npu.synchronize()
        if args.dump_graph:
            print("REMOTE_OFFLOAD_GRAPH_SYNC_DONE", flush=True)
        if args.debug_completion:
            for layer in range(args.layers):
                for group in range(2):
                    words = (
                        completions[0][layer][group]
                        .view(torch.int64)[:8].cpu().tolist()
                    )
                    print(
                        "REMOTE_OFFLOAD_COMPLETION_VALUES "
                        f"layer={layer} group={group} "
                        f"observed={words[0]} expected={words[1]} "
                        f"magic=0x{words[2]:x} "
                        f"aicpu_status=0x{words[3]:x} "
                        f"scatter_status=0x{words[4]:x} "
                        f"aicpu_timeout_value={words[5]} "
                        f"caller_status=0x{words[6]:x} "
                        f"caller_generation={words[7]}",
                        flush=True,
                    )
            state = runtime.debug_graph_state()
            print(
                "REMOTE_OFFLOAD_CPU_DU_DEBUG "
                + json.dumps({
                    key: value.tolist() if isinstance(value, torch.Tensor)
                    else value
                    for key, value in state.items()
                }, sort_keys=True),
                flush=True,
            )
            runtime.cancel()
            print("REMOTE_OFFLOAD_COMPLETION_DEBUG_DONE", flush=True)
            return
        if runtime is not None:
            if args.dump_graph:
                print("REMOTE_OFFLOAD_CPU_DU_WAIT_BEGIN", flush=True)
            runtime.wait_all()
            if args.dump_graph:
                print("REMOTE_OFFLOAD_CPU_DU_WAIT_DONE", flush=True)
        if retained is None or retained[0].shape[-3:] != (
            args.bs * QUERY_COUNT,
            args.heads,
            512,
        ):
            raise RuntimeError("GraphEx SFA 输出 shape 异常")
        if use_cpu_du:
            if not bool((hcomm_counts.cpu() == misses).all()):
                raise RuntimeError("Graph 等价流水 CPU DU union miss 数错误")
            pool_profile = remote_ops.npu_hcomm_kvcache_pool_get_profile(
                channel
            ).cpu().view(torch.uint64).reshape(-1, 16)
            records = pool_profile[
                (pool_profile[:, 0] != 0) & (pool_profile[:, 1] == 1)
            ]
            by_generation = {
                int(row[0]): row for row in records.tolist()
            }
            expected_generations = generation_schedule.reshape(-1).tolist()
            missing = [
                int(value) for value in expected_generations
                if int(value) not in by_generation
            ]
            if missing:
                raise RuntimeError(
                    "Graph 等价流水 AICPU profile缺少generation："
                    f"{missing[:8]} (total={len(missing)})"
                )
            measured_generations = generation_schedule[
                args.warmup:
            ].reshape(-1).tolist()
            measured_records = torch.tensor(
                [by_generation[int(value)] for value in measured_generations],
                dtype=torch.uint64,
            )
            if bool((measured_records[:, 12] != 0).any()):
                raise RuntimeError("Graph 等价流水检测到 AICPU local scatter")
            profile, group_profile = runtime.profile_records()
            host_profile = summarize_cpu_du_profile(
                profile, group_profile, args.warmup
            )
            prepare_detail = args.aicpu_source_mode == "synthetic"
            aicpu_profile = summarize_aicpu_profile(
                measured_records, prepare_detail=prepare_detail
            )
            grouped_aicpu = measured_records.reshape(-1, 2, 16)
            for group in range(2):
                aicpu_profile.update(summarize_aicpu_profile(
                    grouped_aicpu[:, group], f"aicpu_group{group}",
                    prepare_detail=prepare_detail,
                ))
            print(
                "REMOTE_OFFLOAD_HOST_PROFILE_JSON "
                + json.dumps(host_profile, sort_keys=True),
                flush=True,
            )
            print(
                "REMOTE_OFFLOAD_AICPU_PROFILE_JSON "
                + json.dumps(aicpu_profile, sort_keys=True),
                flush=True,
            )
        print(
            "REMOTE_OFFLOAD_656_WORKLOAD_OK "
            f"mode={args.mode} execution={args.execution} "
            f"layers={args.layers} "
            "bs=32 mtp_draft_tokens=3 query_count=4 sparse_tokens=2048 "
            "dense_tail_tokens=256 event_timing=0 aicpu_scatter=0 "
            f"misses_per_request={args.misses_per_request} "
            f"warmup={args.warmup} iterations={args.iterations} "
            f"cpu_du_threads={32 if use_cpu_du else 0} "
            f"cpu_du_first_cpu={args.cpu_du_first_cpu} "
            f"cpu_du_cpu_stride={args.cpu_du_cpu_stride} "
            f"cpu_du_lookup_prefetch_distance="
            f"{args.cpu_du_lookup_prefetch_distance} "
            f"cpu_du_lookup_algorithm={args.cpu_du_lookup_algorithm} "
            f"lidu_impl={'a5_lis_implicit_dba_neon_cpu_du' if use_cpu_du else 'official_c8_qli'} "
            f"cpu_du_persistent={int(use_cpu_du)} "
            f"graph_capture={int(graph_capture)} "
            f"cpu_du_mstx={int(args.cpu_du_mstx and use_cpu_du)} "
            f"graph_safe=1 graph_streams={2 if use_cpu_du else 1} "
            "explicit_npu_host_sync=0 "
            f"graph_equivalent_eager={int(not graph_capture)} "
            f"li_launches_per_layer={2 if use_cpu_du else 1} "
            "sfa_launches_per_layer=1 "
            f"moe_simulated_us={args.moe_us} performance_gate_ready=1 "
            f"aicpu_completion_mode={args.aicpu_completion_mode} "
            f"aicpu_source_mode={args.aicpu_source_mode} "
            f"aicpu_source_ids_real="
            f"{int(args.aicpu_source_mode != 'synthetic')} "
            "buffer_rotation=parity io_bytes=656 "
            "max_subios_per_wqe=0 fixed_wqe_bytes=0",
            flush=True,
        )
    except Exception:
        graph_failed = True
        if runtime is not None:
            state = runtime.debug_graph_state()
            print(
                "REMOTE_OFFLOAD_PIPELINE_FAILURE_CPU_DU "
                + json.dumps({
                    key: value.tolist()
                    if isinstance(value, torch.Tensor) else value
                    for key, value in state.items()
                }, sort_keys=True),
                flush=True,
            )
            runtime.cancel()
        raise
    finally:
        if channel is not None and not graph_failed:
            torch_npu.npu.synchronize()
            remote_ops.npu_hcomm_kvcache_pool_disconnect_raw(channel)


def run() -> None:
    args = parse_args()
    if args.bs <= 0 or args.candidate_seqlen != 131072:
        raise ValueError("当前固定矩阵要求 bs>0 且 candidate-seqlen=131072")
    if args.lanes != 1:
        raise ValueError("当前硬件矩阵固定 lanes=1（对应 Pool jetty-count=1）")
    if args.candidate_seqlen % BLOCK_SIZE:
        raise ValueError("candidate-seqlen 必须是 128 的倍数")
    if args.heads not in (32, 64):
        raise ValueError("A5 C8 LI heads 只支持 32 或 64")
    if args.mode == "li_cpu_du_implicit_dba" and args.heads != 32:
        raise ValueError("li_cpu_du_implicit_dba 的 LIS 当前固定 heads=32")
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("要求 warmup>=0 且 iterations>0")
    if (
        args.mode == "li_cpu_du_implicit_dba"
        and (args.warmup + args.iterations) * args.layers * 2 > 8192
    ):
        raise ValueError("Graph 等价流水 AICPU profile调用数不能超过8192")
    if args.debug_completion and (
        args.execution != "graphex"
        or args.mode != "li_cpu_du_implicit_dba"
        or args.warmup != 0
        or args.iterations != 1
        or args.layers != 1
    ):
        raise ValueError(
            "--debug-completion 固定要求 graphex/隐式DBA/"
            "warmup=0/iterations=1/layers=1"
        )
    use_cpu_du = args.mode == "li_cpu_du_implicit_dba"
    if args.aicpu_source_mode != "swapped" and not use_cpu_du:
        raise ValueError(
            "--aicpu-source-mode 非 swapped 只支持 li_cpu_du_implicit_dba"
        )
    if args.cpu_du_first_cpu < -1:
        raise ValueError("cpu-du-first-cpu 必须 >=-1")
    if args.cpu_du_cpu_stride < 1:
        raise ValueError("cpu-du-cpu-stride 必须为正数")
    if not 0 <= args.cpu_du_commit_prefetch_distance <= C8_UNION_CAP:
        raise ValueError("cpu-du-commit-prefetch-distance 必须在[0,8192]内")
    if not 0 <= args.cpu_du_lookup_prefetch_distance <= TOPK:
        raise ValueError("cpu-du-lookup-prefetch-distance 必须在[0,2048]内")
    if use_cpu_du and (args.bs != 32 or args.cpu_du_threads not in (0, 32)):
        raise ValueError(
            "li_cpu_du_implicit_dba 当前固定 bs=32、cpu-du-threads=32"
        )
    remote_ops, make_mtp_case = load_dependencies()
    device = torch.device(args.device)
    torch_npu.npu.set_device(device)
    if use_cpu_du:
        affinity = os.sched_getaffinity(0) if hasattr(
            os, "sched_getaffinity"
        ) else ()
        print(
            "REMOTE_OFFLOAD_CPU_THREAD_CONFIG "
            f"cpu_du_std_threads=32 first_cpu={args.cpu_du_first_cpu} "
            f"cpu_stride={args.cpu_du_cpu_stride} "
            f"process_affinity_cpus={len(affinity) if affinity else -1} "
            f"torch_intraop_threads={torch.get_num_threads()} "
            f"torch_interop_threads={torch.get_num_interop_threads()}",
            flush=True,
        )
    if args.mode in ("no_offload", "li_cpu_du_implicit_dba"):
        run_graph_equivalent(args, remote_ops, make_mtp_case, device)
        return
    if args.execution == "graphex":
        raise ValueError("graphex 当前只支持 no_offload/隐式 DBA")

    # 这里只保留两条历史 NPU-LIDU eager 功能模式；no_offload 和 CPU DU
    # 已统一从上方进入 Graph 等价流水，旧 eager 实现不再可达。
    controlled_misses = (
        0 if args.mode == "no_offload" else args.misses_per_request
    )
    # 四条路径共用完全相同的 C8 MTP3 输入和初始 residency。CPU DU 路径
    # 只拆开 LI/DU，不再混入 BF16 standard LI 精度和 kernel 的差异。
    case = make_mtp_case(
        device=device,
        batch=args.bs,
        heads=args.heads,
        source_len=args.candidate_seqlen,
        query_counts=[QUERY_COUNT] * args.bs,
        budgets=[CACHE_TOKENS] * args.bs,
        miss_range=(controlled_misses, controlled_misses),
        pool_extra=7,
        seed=args.seed,
    )
    run_count = args.warmup + args.iterations
    pools = (
        [] if use_cpu_du
        else [case.initial_pool.clone() for _ in range(run_count)]
    )
    attention_slots, actual_q, resident = make_attention_slots(device, args.bs)
    hbm_table, hbm_blocks = make_hbm_table(device, args.bs)
    packed_hbm = torch.zeros(
        (hbm_blocks, BLOCK_SIZE, 1, PACKED_BYTES),
        dtype=torch.int8, device=device,
    )
    attention_query = torch.empty(
        (args.bs * QUERY_COUNT, args.heads, 576),
        dtype=torch.bfloat16, device=device,
    ).uniform_(-0.5, 0.5)
    scale = 576 ** -0.5

    # Hcomm 使用固定 16384 容量 metadata；C8 LIDU 的 8192 union 在下方
    # 适配到该 ABI。
    miss_sources_out = torch.empty(
        (args.bs, UNION_CAP), dtype=torch.int32, device=device
    )
    miss_destinations_out = torch.empty_like(miss_sources_out)
    topk_out = torch.empty(
        (args.bs * QUERY_COUNT, 1, TOPK),
        dtype=torch.int32, device=device,
    )
    topk_source_out = torch.empty_like(topk_out)
    topk_miss_count_out = torch.empty(
        (args.bs * QUERY_COUNT,), dtype=torch.int32, device=device
    )
    counts_out = torch.empty((args.bs,), dtype=torch.int32, device=device)
    c8_miss_sources = None
    c8_miss_destinations = None
    if not use_cpu_du:
        c8_miss_sources = torch.empty(
            (args.bs, C8_UNION_CAP), dtype=torch.int32, device=device
        )
        c8_miss_destinations = torch.empty_like(c8_miss_sources)
    ready = torch.ones((1,), dtype=torch.int32, device=device)

    channel: int | None = None
    staging = None
    remote_table = None
    if args.mode != "no_offload":
        defer = (
            args.mode == "lidu_aicpu_defer_aiv_poll"
            or (use_cpu_du and args.aicpu_completion_mode == "aiv")
        )
        channel = remote_ops.npu_hcomm_kvcache_pool_connect_raw_packed(
            args.device_eid,
            args.device_phy_id,
            args.pool_ip,
            args.control_port,
            packed_hbm,
            args.lanes,
            100,
            defer,
            0,  # 内存池最大聚合率。
            0,  # 不启用盘模型的固定 WQE 粒度。
        )
        _, _, pool_gva, pool_bytes = remote_ops.npu_hcomm_kvcache_pool_get_raw_context(channel)
        remote_table = make_remote_table(
            device, int(pool_gva), int(pool_bytes), args.bs, args.candidate_seqlen
        )
        staging_bytes = remote_ops.npu_hcomm_kvcache_pool_get_staging(channel)
        staging = staging_bytes.narrow(
            0, 0, args.bs * args.misses_per_request * PACKED_BYTES
        ).view(-1, PACKED_BYTES)

    cpu_threads = 32 if use_cpu_du else 0
    cpu_runtime = None
    topk_ring = None
    ready_flags = None
    source_ids_out = None
    evicted_source_ids = None
    union_miss_masks = None
    union_hit_source_ids = None
    union_hit_slots = None
    union_hit_ref_counts = None
    union_hit_masks = None
    union_hit_counts = None
    if use_cpu_du:
        topk_ring = empty_swapped_int32(
            (run_count, args.bs * QUERY_COUNT, 1, TOPK), device
        )
        topk_ring.fill_(-1)
        swapped_attention = empty_swapped_int32(attention_slots.shape, device)
        swapped_attention.copy_(attention_slots)
        attention_slots = swapped_attention
        source_ids_out = empty_swapped_int32(
            (args.bs * QUERY_COUNT, TOPK), device
        )
        topk_miss_count_out = empty_swapped_int32(
            (args.bs * QUERY_COUNT,), device
        )
        miss_sources_out = empty_swapped_int32(
            (args.bs, 1, UNION_CAP), device
        )
        miss_destinations_out = empty_swapped_int32(
            miss_sources_out.shape, device
        )
        counts_out = empty_swapped_int32((args.bs,), device)
        evicted_source_ids = empty_swapped_int32(
            (args.bs, C8_UNION_CAP), device
        )
        union_miss_masks = empty_swapped_int32(
            (args.bs, C8_UNION_CAP), device
        )
        union_hit_source_ids = empty_swapped_int32(
            (args.bs, C8_UNION_CAP), device
        )
        union_hit_slots = empty_swapped_int32(
            (args.bs, C8_UNION_CAP), device
        )
        union_hit_ref_counts = empty_swapped_int32(
            (args.bs, C8_UNION_CAP), device
        )
        union_hit_masks = empty_swapped_int32(
            (args.bs, C8_UNION_CAP), device
        )
        union_hit_counts = empty_swapped_int32((args.bs,), device)
        ready_flags = empty_swapped_int32((run_count, 2), device)
        ready_flags.zero_()
        torch_npu.npu.synchronize()

        base_states = initial_cpu_states(case, args.bs)
        generation_states = base_states.unsqueeze(0).repeat(
            run_count, 1, 1
        ).contiguous()
        cpu_runtime = remote_ops.SwappedCpuDuImplicitDbaRuntime(
            first_cpu=args.cpu_du_first_cpu,
            state_commit_mode={
                "before_publish": 0,
                "after_publish": 1,
                "skip": 2,
            }[args.cpu_du_state_commit_mode],
            commit_prefetch_distance=args.cpu_du_commit_prefetch_distance,
            lookup_prefetch_distance=
                args.cpu_du_lookup_prefetch_distance,
            lookup_algorithm={
                "dense": 0, "sort_merge": 4, "sorted_merge_neon": 5,
            }[args.cpu_du_lookup_algorithm],
            cpu_stride=args.cpu_du_cpu_stride,
            enable_mstx=args.cpu_du_mstx,
        )
        cpu_runtime.register_pipeline(
            topk_ring=topk_ring,
            initial_states=generation_states,
            cache_budgets=torch.full(
                (args.bs,), CACHE_TOKENS, dtype=torch.int32
            ),
            candidate_lengths=torch.full(
                (args.bs,), args.candidate_seqlen, dtype=torch.int32
            ),
            source_ids=source_ids_out,
            attention_slots=attention_slots,
            query_miss_counts=topk_miss_count_out,
            hcomm_sources=miss_sources_out,
            hcomm_destinations=miss_destinations_out,
            hcomm_counts=counts_out,
            evicted_source_ids=evicted_source_ids,
            union_miss_masks=union_miss_masks,
            union_hit_source_ids=union_hit_source_ids,
            union_hit_slots=union_hit_slots,
            union_hit_ref_counts=union_hit_ref_counts,
            union_hit_masks=union_hit_masks,
            union_hit_counts=union_hit_counts,
            ready_flags=ready_flags,
        )
        cpu_runtime.start()

    host_samples: dict[str, list[float]] = defaultdict(list)
    profile_host_iteration = False

    def measure_host(stage: str, function):
        begin = time.perf_counter_ns()
        result = function()
        if profile_host_iteration:
            host_samples[stage].append(
                (time.perf_counter_ns() - begin) / 1000.0
            )
        return result

    def run_sfa() -> torch.Tensor:
        return remote_ops.sparse_tail_attention_mtp_c8(
            attention_query,
            packed_hbm.view(torch.float8_e4m3fn),
            attention_slots,
            hbm_table,
            actual_q,
            resident,
            scale,
        )

    def npu_lidu(pool: torch.Tensor) -> None:
        assert c8_miss_sources is not None
        assert c8_miss_destinations is not None
        torch.ops.nanovllm_dsa.fused_li_manage_mtp_c8_out.default(
            case.query,
            case.key,
            case.weights,
            case.query_scale,
            case.key_scale,
            case.actual_q,
            case.req_entries,
            pool,
            case.cache_tokens,
            case.candidate_lens,
            case.block_table,
            topk_source_out,
            topk_out,
            topk_miss_count_out,
            c8_miss_sources,
            c8_miss_destinations,
            counts_out,
        )
        # Hcomm/AIV 的当前 metadata ABI 固定为 [B,1,16384]，C8 MTP
        # LIDU 的数学 union 上限为 8192。只复制有效前缀，后半段不会被
        # copy_counts 消费。
        miss_sources_out[:, :C8_UNION_CAP].copy_(c8_miss_sources)
        miss_destinations_out[:, :C8_UNION_CAP].copy_(
            c8_miss_destinations
        )
        attention_slots[:, :, :TOPK].copy_(topk_out)

    def npu_c8_li_cpu_du(iteration: int) -> None:
        assert cpu_runtime is not None
        assert topk_ring is not None
        # LIS 保持一次完整 BS=32 launch；CPU 直接消费每路升序 TopK，
        # 默认走NEON四路归并，不再在关键路径做radix sort。
        measure_host(
            "c8_li_submit_host",
            lambda: remote_ops.quant_lightning_indexer_sorted_out(
                case.query,
                case.key,
                case.weights,
                case.query_scale,
                case.key_scale,
                case.actual_q,
                case.candidate_lens,
                case.block_table,
                topk_ring[iteration],
            ),
        )

    def remote_io_and_scatter(
        sources: torch.Tensor | None = None,
        destinations: torch.Tensor | None = None,
        counts: torch.Tensor | None = None,
    ) -> None:
        assert channel is not None and remote_table is not None and staging is not None
        # Hcomm 使用 [B,1,16384]；CPU DU 已原生生成这个布局，C8 LIDU
        # 则在 npu_lidu() 中把 8192 项有效前缀复制进来。
        sources = (
            miss_sources_out.unsqueeze(1) if sources is None else sources
        )
        destinations = (
            miss_destinations_out.unsqueeze(1)
            if destinations is None else destinations
        )
        counts = counts_out if counts is None else counts
        completion = measure_host(
            "completion_get_host",
            lambda: remote_ops.npu_hcomm_kvcache_pool_get_next_completion(
                channel
            ),
        )
        measure_host(
            "aicpu_io_submit_host",
            lambda: remote_ops.npu_hcomm_kvcache_io(
                packed_hbm,
                hbm_table,
                remote_table,
                sources,
                destinations,
                counts,
                ready,
                0,
            ),
        )
        measure_host(
            "aiv_scatter_submit_host",
            lambda: torch.ops.custom.npu_scatter_io_from_staging_c8.default(
                packed_hbm.view(torch.uint8).reshape(
                    hbm_blocks, BLOCK_SIZE, PACKED_BYTES
                ),
                staging,
                completion,
                hbm_table,
                destinations,
                counts,
            ),
        )

    def implicit_dba_io(iteration: int) -> torch.npu.Event:
        assert channel is not None and remote_table is not None
        assert staging is not None and ready_flags is not None
        assert miss_sources_out.dim() == 3
        io_done = torch.npu.Event()
        for group in range(2):
            begin = group * IO_UBATCH_REQUESTS
            hbm_view = hbm_table.narrow(0, begin, IO_UBATCH_REQUESTS)
            remote_view = remote_table.narrow(
                0, begin, IO_UBATCH_REQUESTS
            )
            source_view = miss_sources_out.narrow(
                0, begin, IO_UBATCH_REQUESTS
            )
            destination_view = miss_destinations_out.narrow(
                0, begin, IO_UBATCH_REQUESTS
            )
            count_view = counts_out.narrow(
                0, begin, IO_UBATCH_REQUESTS
            )
            ready_view = ready_flags[iteration].narrow(0, group, 1)
            completion = measure_host(
                f"io{group}_completion_get_host",
                lambda: remote_ops.npu_hcomm_kvcache_pool_get_next_completion(
                    channel
                ),
            )
            measure_host(
                f"io{group}_aicpu_submit_host",
                lambda: remote_ops.npu_hcomm_kvcache_io(
                    packed_hbm,
                    hbm_view,
                    remote_view,
                    source_view,
                    destination_view,
                    count_view,
                    ready_view,
                    0,
                ),
            )
            measure_host(
                f"io{group}_aiv_scatter_submit_host",
                lambda: torch.ops.custom.npu_scatter_io_from_staging_c8.default(
                    packed_hbm.view(torch.uint8).reshape(
                        hbm_blocks, BLOCK_SIZE, PACKED_BYTES
                    ),
                    staging.narrow(
                        0, 0,
                        IO_UBATCH_REQUESTS * args.misses_per_request,
                    ),
                    completion,
                    hbm_view,
                    destination_view,
                    count_view,
                ),
            )
        io_done.record()
        return io_done

    try:
        retained = []
        retained_events = []
        compute_stream = torch.npu.current_stream(device)
        io_stream = torch.npu.Stream(device=device) if use_cpu_du else None
        for iteration in range(run_count):
            profile_host_iteration = iteration >= args.warmup
            if use_cpu_du:
                npu_c8_li_cpu_du(iteration)
                assert io_stream is not None
                with torch.npu.stream(io_stream):
                    io_done = implicit_dba_io(iteration)
                measure_host(
                    "io_event_wait_submit_host",
                    lambda: compute_stream.wait_event(io_done),
                )
                retained_events.append(io_done)
            else:
                measure_host(
                    "lidu_submit_host", lambda: npu_lidu(pools[iteration])
                )
            if args.mode != "no_offload" and cpu_runtime is None:
                remote_io_and_scatter()
            retained.append(measure_host("sfa_submit_host", run_sfa))
        torch_npu.npu.synchronize()
        if cpu_runtime is not None:
            cpu_runtime.wait_all()
        if not retained or retained[-1].shape != (
            args.bs * QUERY_COUNT, args.heads, 512
        ):
            raise RuntimeError("SFA 输出 shape 异常")
        if channel is not None:
            final_counts = counts_out.cpu()
            expected_counts = torch.full_like(
                final_counts, args.misses_per_request
            )
            if not torch.equal(final_counts, expected_counts):
                raise RuntimeError(
                    "C8 LIDU/C8 LI+CPU DU 的最终 union miss 数与矩阵参数不一致："
                    f"actual={final_counts.tolist()}"
                )
            profile = remote_ops.npu_hcomm_kvcache_pool_get_profile(channel)
            words = profile.cpu().view(torch.uint64).reshape(-1, 16)
            records = words[(words[:, 0] != 0) & (words[:, 1] == 1)]
            expected_records = run_count * (2 if use_cpu_du else 1)
            if records.size(0) < expected_records:
                raise RuntimeError(
                    f"AICPU profile 只有 {records.size(0)} 条，"
                    f"期望至少 {expected_records} 条"
                )
            ordered_rows = sorted(records.tolist(), key=lambda row: int(row[0]))
            ordered_records = torch.tensor(
                ordered_rows[-expected_records:], dtype=torch.uint64
            )
            if bool((ordered_records[:, 12] != 0).any()):
                raise RuntimeError("检测到 AICPU local scatter，违反 IO-only 约束")
            measured_records = ordered_records[
                args.warmup * (2 if use_cpu_du else 1):
            ]
            prepare_detail = args.aicpu_source_mode == "synthetic"
            aicpu_profile = summarize_aicpu_profile(
                measured_records, prepare_detail=prepare_detail
            )
            if use_cpu_du:
                grouped_aicpu = measured_records.reshape(-1, 2, 16)
                for group in range(2):
                    aicpu_profile.update(summarize_aicpu_profile(
                        grouped_aicpu[:, group], f"aicpu_group{group}",
                        prepare_detail=prepare_detail,
                    ))
            print(
                "REMOTE_OFFLOAD_AICPU_PROFILE_JSON "
                + json.dumps(aicpu_profile, sort_keys=True),
                flush=True,
            )
        lidu_impl = (
            "a5_lis_implicit_dba_neon_cpu_du" if use_cpu_du
            else "ops_a5_2802bdd"
        )
        host_profile = {}
        for stage, samples in sorted(host_samples.items()):
            if len(samples) != args.iterations:
                raise RuntimeError(
                    f"Host profiling 样本数错误：stage={stage} "
                    f"actual={len(samples)} expected={args.iterations}"
                )
            host_profile[f"{stage}_p50_us"] = statistics.median(samples)
            host_profile[f"{stage}_p90_us"] = sorted(samples)[
                math.ceil(0.9 * len(samples)) - 1
            ]
        if cpu_runtime is not None:
            request_profile, group_profile = cpu_runtime.profile_records()
            host_profile.update(summarize_cpu_du_profile(
                request_profile, group_profile, args.warmup
            ))
        print(
            "REMOTE_OFFLOAD_HOST_PROFILE_JSON "
            + json.dumps(host_profile, sort_keys=True),
            flush=True,
        )
        print(
            "REMOTE_OFFLOAD_656_WORKLOAD_OK "
            f"mode={args.mode} bs={args.bs} mtp_draft_tokens=3 "
            f"query_count=4 sparse_tokens=2048 dense_tail_tokens=256 "
            f"candidate_seqlen={args.candidate_seqlen} "
            f"misses_per_request={args.misses_per_request} "
            f"cpu_du_state_commit_mode={args.cpu_du_state_commit_mode} "
            "cpu_du_commit_metadata=cpu_local "
            f"cpu_du_commit_prefetch_distance="
            f"{args.cpu_du_commit_prefetch_distance} "
            f"cpu_du_lookup_prefetch_distance="
            f"{args.cpu_du_lookup_prefetch_distance} "
            f"cpu_du_lookup_algorithm={args.cpu_du_lookup_algorithm} "
            f"cpu_du_cpu_stride={args.cpu_du_cpu_stride} "
            f"warmup={args.warmup} iterations={args.iterations} "
            f"event_timing=0 aicpu_scatter=0 "
            f"cpu_du_threads={cpu_threads if cpu_runtime is not None else 0} "
            f"cpu_du_persistent={int(cpu_runtime is not None)} "
            f"cpu_du_mstx={int(args.cpu_du_mstx and use_cpu_du)} "
            "graph_capture=0 graph_safe=0 "
            "explicit_npu_host_sync=0 "
            f"aicpu_profile_verified={int(channel is not None)} io_bytes=656 "
            "max_subios_per_wqe=0 fixed_wqe_bytes=0 "
            f"io_ubatch_requests={IO_UBATCH_REQUESTS if use_cpu_du else 0} "
            f"aicpu_io_calls_per_iteration={2 if use_cpu_du else int(channel is not None)} "
            f"aicpu_completion_mode={args.aicpu_completion_mode} "
            f"lidu_impl={lidu_impl} li_dtype=fp8_e4m3fn li_mtp3=1",
            flush=True,
        )
    finally:
        if channel is not None:
            torch_npu.npu.synchronize()
            remote_ops.npu_hcomm_kvcache_pool_disconnect_raw(channel)


if __name__ == "__main__":
    run()
