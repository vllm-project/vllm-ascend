#!/usr/bin/env python3
"""从 msprof task-time CSV 提取 Remote Offload 算子链性能。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from dataclasses import dataclass
from pathlib import Path


START_TOKENS = {
    # 第二个 token 只用于继续解析切换标准 LIM 前保存的历史 CSV。
    "no_offload": (
        "nanovllmfusedlimanagemtp", "a5fusedlimanagemtpc8",
        "lightningindexer",
    ),
    "lidu_aicpu_poll_aiv": (
        "nanovllmfusedlimanagemtp", "a5fusedlimanagemtpc8",
    ),
    "lidu_aicpu_defer_aiv_poll": (
        "nanovllmfusedlimanagemtp", "a5fusedlimanagemtpc8",
    ),
    "li_cpu_du_implicit_dba": ("lightningindexer",),
    "li_c8_cpu_du_aicpu_poll_aiv": ("lightningindexer",),
}
SFA_TOKENS = ("a5sparsetailattentionmtpc8",)
IO_TOKENS = ("hcommkvcachescattercopy",)
SCATTER_TOKENS = ("scatteriofromstagingc8",)
MOE_TOKENS = ("a5aivdelay",)
HOST_PROFILE_PREFIX = "REMOTE_OFFLOAD_HOST_PROFILE_JSON "
AICPU_PROFILE_PREFIX = "REMOTE_OFFLOAD_AICPU_PROFILE_JSON "


@dataclass(frozen=True)
class Task:
    name: str
    start_us: float
    duration_us: float
    stream_id: str = ""

    @property
    def end_us(self) -> float:
        return self.start_us + self.duration_us


def normalize(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def numeric(value: object) -> float | None:
    try:
        result = float(str(value).strip().rstrip("%"))
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def unit_scale(header: str) -> float:
    lower = header.lower()
    if "(ns)" in lower or "[ns]" in lower or lower.endswith("ns"):
        return 0.001
    if "(ms)" in lower or "[ms]" in lower or lower.endswith("ms"):
        return 1000.0
    return 1.0


def find_column(fieldnames: list[str], alternatives: tuple[str, ...]) -> str | None:
    normalized = [(field, normalize(field)) for field in fieldnames]
    for alternative in alternatives:
        needle = normalize(alternative)
        for field, value in normalized:
            if value == needle:
                return field
    for alternative in alternatives:
        needle = normalize(alternative)
        for field, value in normalized:
            if needle in value:
                return field
    return None


def task_csvs(profile_path: Path) -> list[Path]:
    """返回单个 task-time CSV，或 profiling 目录中的所有候选 CSV。"""
    if profile_path.is_file():
        return [profile_path]
    if not profile_path.is_dir():
        return []
    files = sorted(profile_path.rglob("*.csv"))
    task_time = [path for path in files if "task_time" in path.name.lower()]
    if task_time:
        return task_time
    return [path for path in files if "op_summary" in path.name.lower()]


def read_tasks(profile_path: Path) -> list[Task]:
    tasks: list[Task] = []
    for path in task_csvs(profile_path):
        with path.open(newline="", encoding="utf-8-sig", errors="replace") as stream:
            reader = csv.DictReader(stream)
            fields = list(reader.fieldnames or [])
            # msprof task-time 导出既有空格命名，也有样例中的下划线命名：
            # task_time(us)、task_start(us)、kernel_name。
            start_key = find_column(fields, (
                "Task Start Time", "Start Time", "Task Start", "task_start",
            ))
            duration_key = find_column(fields, (
                "Task Duration", "Duration", "Task Time", "task_time",
            ))
            name_keys = [
                key for key in (
                    find_column(fields, ("Op Name",)),
                    find_column(fields, ("OP Type", "Op Type")),
                    find_column(fields, ("Task Name", "Kernel Name", "kernel_name")),
                    find_column(fields, ("Kernel Type", "kernel_type")),
                ) if key is not None
            ]
            stream_key = find_column(fields, (
                "Stream ID", "Stream Id", "stream_id", "stream",
            ))
            if start_key is None or duration_key is None or not name_keys:
                continue
            for row in reader:
                start = numeric(row.get(start_key))
                duration = numeric(row.get(duration_key))
                if start is None or duration is None or duration < 0:
                    continue
                name = " ".join(str(row.get(key, "")) for key in name_keys)
                tasks.append(Task(
                    name=name,
                    start_us=start * unit_scale(start_key),
                    duration_us=duration * unit_scale(duration_key),
                    stream_id=(
                        str(row.get(stream_key, "")).strip()
                        if stream_key is not None else ""
                    ),
                ))
    if not tasks:
        raise RuntimeError(f"{profile_path} 中没有可解析的 task-time/op-summary 记录")
    return sorted(tasks, key=lambda task: (task.start_us, task.end_us))


def matches(task: Task, tokens: tuple[str, ...]) -> bool:
    name = normalize(task.name)
    return any(token in name for token in tokens)


def invocations(tasks: list[Task], tokens: tuple[str, ...]) -> list[Task]:
    selected = [task for task in tasks if matches(task, tokens)]
    result: list[Task] = []
    for task in selected:
        # 一个 MIX 算子的 AIC/AIV task 可能同名且几乎同时开始；合成一次调用。
        same_stream = result and (
            not task.stream_id or not result[-1].stream_id
            or task.stream_id == result[-1].stream_id
        )
        if result and same_stream and abs(
            task.start_us - result[-1].start_us
        ) <= 2.0:
            previous = result[-1]
            end = max(previous.end_us, task.end_us)
            result[-1] = Task(
                previous.name, min(previous.start_us, task.start_us),
                end - min(previous.start_us, task.start_us),
                previous.stream_id or task.stream_id,
            )
        else:
            result.append(task)
    return result


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def stage_samples(
    tasks: list[Task], tokens: tuple[str, ...], warmup: int, iterations: int,
) -> list[float]:
    calls = invocations(tasks, tokens)
    selected = calls[-(warmup + iterations) :]
    return [
        task.duration_us for task in selected[warmup : warmup + iterations]
    ]


def paired_stage_samples(
    tasks: list[Task], tokens: tuple[str, ...], warmup: int, iterations: int,
    member: int | None = None,
) -> list[float]:
    """隐式 DBA 每轮有两个同类 task；按 IO stream 提交顺序两两配对。"""

    required = warmup + iterations
    calls = invocations(tasks, tokens)[-(required * 2) :]
    if len(calls) != required * 2:
        raise RuntimeError(
            f"隐式 DBA stage 调用数不足：actual={len(calls)} "
            f"required={required * 2}"
        )
    pairs = [calls[index : index + 2] for index in range(0, len(calls), 2)]
    selected = pairs[warmup : warmup + iterations]
    if member is not None:
        return [pair[member].duration_us for pair in selected]
    return [sum(task.duration_us for task in pair) for pair in selected]


def grouped_stage_samples(
    tasks: list[Task], tokens: tuple[str, ...], warmup: int,
    iterations: int, members: int, member: int | None = None,
) -> list[float]:
    required = warmup + iterations
    calls = invocations(tasks, tokens)[-(required * members) :]
    if len(calls) != required * members:
        raise RuntimeError(
            f"GraphEx stage 调用数不足：actual={len(calls)} "
            f"required={required * members}"
        )
    groups = [
        calls[index : index + members]
        for index in range(0, len(calls), members)
    ][warmup :]
    if member is not None:
        return [group[member].duration_us for group in groups]
    return [sum(task.duration_us for task in group) for group in groups]


def grouped_invocations(
    tasks: list[Task], tokens: tuple[str, ...], required: int, members: int,
) -> list[list[Task]]:
    calls = invocations(tasks, tokens)[-(required * members) :]
    if len(calls) != required * members:
        raise RuntimeError(
            f"GraphEx 调用数不足：actual={len(calls)} "
            f"required={required * members}"
        )
    return [
        calls[index : index + members]
        for index in range(0, len(calls), members)
    ]


def grouped_ubatch_samples(
    tasks: list[Task], tokens: tuple[str, ...], warmup: int,
    iterations: int, layers: int, ubatch: int,
) -> list[float]:
    groups = grouped_invocations(
        tasks, tokens, warmup + iterations, layers * 2
    )[warmup:]
    return [
        sum(group[layer * 2 + ubatch].duration_us for layer in range(layers))
        for group in groups
    ]


def stage_statistics(samples: list[float], prefix: str) -> dict[str, float]:
    if not samples:
        return {
            f"{prefix}_p50_us": 0.0,
            f"{prefix}_p90_us": 0.0,
            f"{prefix}_avg_us": 0.0,
        }
    return {
        f"{prefix}_p50_us": statistics.median(samples),
        f"{prefix}_p90_us": percentile(samples, 0.90),
        f"{prefix}_avg_us": statistics.mean(samples),
    }


def read_host_profile(profile_path: Path) -> dict[str, float]:
    """读取workload写入msprof.log的Host与AICPU分阶段统计。"""

    if profile_path.is_file():
        candidates = [profile_path.parent / "msprof.log"]
    else:
        candidates = [profile_path / "msprof.log"]
        if profile_path.is_dir():
            candidates.extend(sorted(profile_path.rglob("msprof.log")))
    result: dict[str, float] = {}
    for path in dict.fromkeys(candidates):
        if not path.is_file():
            continue
        for line in path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            prefix = next((
                value for value in (HOST_PROFILE_PREFIX, AICPU_PROFILE_PREFIX)
                if value in line
            ), None)
            if prefix is None:
                continue
            marker = line.find(prefix)
            payload = line[marker + len(prefix) :]
            values = json.loads(payload)
            if not isinstance(values, dict):
                raise RuntimeError(f"{path} 中 Host profiling 不是 JSON object")
            for key, value in values.items():
                parsed = numeric(value)
                if parsed is not None:
                    result[str(key)] = parsed
    return result


def timeline_statistics(
    tasks: list[Task], mode: str, warmup: int, iterations: int,
) -> dict[str, float]:
    """按同一次调用配对 task，量化各算子之间未被 stage duration 覆盖的空洞。"""

    required = warmup + iterations
    starts = invocations(tasks, START_TOKENS[mode])[-required:]
    sfas = invocations(tasks, SFA_TOKENS)[-required:]
    if len(starts) != required or len(sfas) != required:
        raise RuntimeError("无法构造完整的 LI/LIDU→SFA 时间线")

    remote = mode != "no_offload"
    implicit_dba = mode == "li_cpu_du_implicit_dba"
    calls_per_iteration = 2 if implicit_dba else 1
    io_required = required * calls_per_iteration
    ios = invocations(tasks, IO_TOKENS)[-io_required:] if remote else []
    scatters = (
        invocations(tasks, SCATTER_TOKENS)[-io_required:] if remote else []
    )
    if remote and (len(ios) != io_required or len(scatters) != io_required):
        raise RuntimeError(
            f"无法构造完整远端时间线：io={len(ios)} "
            f"scatter={len(scatters)} required={io_required}"
        )

    values: dict[str, list[float]] = {
        "index_to_io_gap": [],
        "io_to_scatter_gap": [],
        "ubatch_handoff_gap": [],
        "ubatch1_io_to_scatter_gap": [],
        "scatter_to_sfa_gap": [],
        "index_to_sfa_gap": [],
        "total_gap": [],
        "bridge_device_task": [],
        "bridge_non_device_gap": [],
        "li_io_overlap": [],
        "li_scatter_overlap": [],
    }
    for index, (start, sfa) in enumerate(zip(starts, sfas)):
        if remote:
            io_index = index * calls_per_iteration
            io = ios[io_index]
            scatter = scatters[io_index]
            last_io = ios[io_index + calls_per_iteration - 1]
            last_scatter = scatters[io_index + calls_per_iteration - 1]
            first_gap = io.start_us - start.end_us
            second_gap = scatter.start_us - io.end_us
            third_gap = sfa.start_us - last_scatter.end_us
            handoff_gap = (
                ios[io_index + 1].start_us - scatter.end_us
                if implicit_dba else 0.0
            )
            ubatch1_io_to_scatter_gap = (
                last_scatter.start_us - last_io.end_us
                if implicit_dba else 0.0
            )
            bridge_tasks = [
                task for task in tasks
                if task.start_us >= start.end_us
                and task.end_us <= io.start_us
            ]
            values["index_to_io_gap"].append(first_gap)
            values["io_to_scatter_gap"].append(second_gap)
            values["ubatch_handoff_gap"].append(handoff_gap)
            values["ubatch1_io_to_scatter_gap"].append(
                ubatch1_io_to_scatter_gap
            )
            values["scatter_to_sfa_gap"].append(third_gap)
            values["index_to_sfa_gap"].append(0.0)
            values["total_gap"].append(
                max(0.0, first_gap) + max(0.0, second_gap) +
                max(0.0, handoff_gap) +
                max(0.0, ubatch1_io_to_scatter_gap) +
                max(0.0, third_gap)
            )
            bridge_device = sum(task.duration_us for task in bridge_tasks)
            values["bridge_device_task"].append(bridge_device)
            values["bridge_non_device_gap"].append(
                first_gap - bridge_device
            )
            values["li_io_overlap"].append(sum(
                max(
                    0.0,
                    min(start.end_us, item.end_us) -
                    max(start.start_us, item.start_us),
                )
                for item in ios[io_index : io_index + calls_per_iteration]
            ))
            values["li_scatter_overlap"].append(sum(
                max(
                    0.0,
                    min(start.end_us, item.end_us) -
                    max(start.start_us, item.start_us),
                )
                for item in scatters[
                    io_index : io_index + calls_per_iteration
                ]
            ))
        else:
            gap = sfa.start_us - start.end_us
            values["index_to_io_gap"].append(0.0)
            values["io_to_scatter_gap"].append(0.0)
            values["ubatch_handoff_gap"].append(0.0)
            values["ubatch1_io_to_scatter_gap"].append(0.0)
            values["scatter_to_sfa_gap"].append(0.0)
            values["index_to_sfa_gap"].append(gap)
            values["total_gap"].append(gap)
            values["bridge_device_task"].append(0.0)
            values["bridge_non_device_gap"].append(0.0)
            values["li_io_overlap"].append(0.0)
            values["li_scatter_overlap"].append(0.0)

    result: dict[str, float] = {}
    for name, samples in values.items():
        measured = samples[warmup : warmup + iterations]
        result[f"{name}_p50_us"] = statistics.median(measured)
        result[f"{name}_p90_us"] = percentile(measured, 0.90)
    return result


def graphex_timeline_statistics(
    tasks: list[Task], mode: str, warmup: int, iterations: int,
    layers: int, li_calls_per_layer: int,
) -> dict[str, object]:
    required = warmup + iterations
    starts = grouped_invocations(
        tasks, START_TOKENS[mode], required, layers * li_calls_per_layer
    )
    sfas = grouped_invocations(tasks, SFA_TOKENS, required, layers)
    remote = mode != "no_offload"
    ios = (
        grouped_invocations(tasks, IO_TOKENS, required, layers * 2)
        if remote else [[] for _ in range(required)]
    )
    scatters = (
        grouped_invocations(tasks, SCATTER_TOKENS, required, layers * 2)
        if remote else [[] for _ in range(required)]
    )
    values = {
        name: [] for name in (
            "index_to_io_gap", "io_to_scatter_gap",
            "ubatch_handoff_gap", "ubatch1_io_to_scatter_gap",
            "scatter_to_sfa_gap", "index_to_sfa_gap", "total_gap",
            "bridge_device_task", "bridge_non_device_gap",
            "li_io_overlap", "li_scatter_overlap",
        )
    }
    hcomm0_li1_overlaps: list[float] = []
    hcomm1_scatter0_overlaps: list[float] = []
    li1_before_scatter0: list[float] = []
    distinct_streams: list[float | None] = []
    def overlap(left: Task, right: Task) -> float:
        return max(
            0.0,
            min(left.end_us, right.end_us)
            - max(left.start_us, right.start_us),
        )

    for step_starts, step_sfas, step_ios, step_scatters in zip(
        starts, sfas, ios, scatters
    ):
        if remote:
            first_gap = step_ios[0].start_us - step_starts[0].end_us
            io_scatter = step_scatters[0].start_us - step_ios[0].end_us
            handoff = step_ios[1].start_us - step_scatters[0].end_us
            second_gap = step_scatters[1].start_us - step_ios[1].end_us
            last_gap = step_sfas[-1].start_us - step_scatters[-1].end_us
            bridge = [
                task for task in tasks
                if task.start_us >= step_starts[0].end_us
                and task.end_us <= step_ios[0].start_us
            ]
            values["index_to_io_gap"].append(first_gap)
            values["io_to_scatter_gap"].append(io_scatter)
            values["ubatch_handoff_gap"].append(handoff)
            values["ubatch1_io_to_scatter_gap"].append(second_gap)
            values["scatter_to_sfa_gap"].append(last_gap)
            values["index_to_sfa_gap"].append(0.0)
            values["total_gap"].append(max(
                0.0,
                step_sfas[-1].end_us - step_starts[0].start_us
                - sum(item.duration_us for item in step_starts)
                - sum(item.duration_us for item in step_sfas),
            ))
            bridge_device = sum(task.duration_us for task in bridge)
            values["bridge_device_task"].append(bridge_device)
            values["bridge_non_device_gap"].append(first_gap - bridge_device)
            for name, stream_tasks in (
                ("li_io_overlap", step_ios),
                ("li_scatter_overlap", step_scatters),
            ):
                values[name].append(sum(
                    max(
                        0.0,
                        min(li.end_us, item.end_us)
                        - max(li.start_us, item.start_us),
                    )
                    for li in step_starts for item in stream_tasks
                ))
            for layer in range(layers):
                li0 = step_starts[layer * li_calls_per_layer]
                li1 = (
                    step_starts[layer * li_calls_per_layer + 1]
                    if li_calls_per_layer == 2 else li0
                )
                hcomm0 = step_ios[layer * 2]
                hcomm1 = step_ios[layer * 2 + 1]
                scatter0 = step_scatters[layer * 2]
                hcomm0_li1_overlaps.append(overlap(hcomm0, li1))
                hcomm1_scatter0_overlaps.append(overlap(hcomm1, scatter0))
                li1_before_scatter0.append(
                    float(li1.start_us < scatter0.start_us)
                )
                distinct_streams.append(
                    float(hcomm0.stream_id != li0.stream_id)
                    if hcomm0.stream_id and li0.stream_id else None
                )
        else:
            gap = step_sfas[0].start_us - step_starts[-1].end_us
            for name in values:
                values[name].append(gap if name in (
                    "index_to_sfa_gap", "total_gap"
                ) else 0.0)
    result: dict[str, object] = {}
    for name, samples in values.items():
        measured = samples[warmup : warmup + iterations]
        result[f"{name}_p50_us"] = statistics.median(measured)
        result[f"{name}_p90_us"] = percentile(measured, 0.90)
    if remote and li_calls_per_layer == 2:
        measured_begin = warmup * layers
        measured_end = (warmup + iterations) * layers
        result.update(stage_statistics(
            hcomm0_li1_overlaps[measured_begin:measured_end],
            "hcomm0_li1_overlap",
        ))
        result.update(stage_statistics(
            hcomm1_scatter0_overlaps[measured_begin:measured_end],
            "hcomm1_scatter0_overlap",
        ))
        ordered = li1_before_scatter0[measured_begin:measured_end]
        result["li1_before_scatter0_rate"] = statistics.mean(ordered)
        streams = [
            value for value in distinct_streams[measured_begin:measured_end]
            if value is not None
        ]
        result["io_compute_distinct_stream_rate"] = (
            statistics.mean(streams) if streams else -1.0
        )
        streams_ok = not streams or all(value == 1.0 for value in streams)
        result["schedule_gate"] = (
            "pass" if ordered and all(value == 1.0 for value in ordered)
            and streams_ok
            else "fail"
        )

        step = warmup
        timeline_tasks: list[tuple[str, Task]] = []
        for layer in range(min(layers, 2)):
            for member in range(li_calls_per_layer):
                timeline_tasks.append((
                    f"layer{layer}.li{member}",
                    starts[step][layer * li_calls_per_layer + member],
                ))
            for member in range(2):
                timeline_tasks.extend((
                    (f"layer{layer}.hcomm{member}",
                     ios[step][layer * 2 + member]),
                    (f"layer{layer}.scatter{member}",
                     scatters[step][layer * 2 + member]),
                ))
            timeline_tasks.append((f"layer{layer}.sfa", sfas[step][layer]))
        first_measured_timeline = [
            {
                "stage": name,
                "start_us": round(task.start_us, 3),
                "end_us": round(task.end_us, 3),
                "duration_us": round(task.duration_us, 3),
                "stream_id": task.stream_id,
            }
            for name, task in sorted(
                timeline_tasks, key=lambda item: item[1].start_us
            )
        ]
        result["first_measured_timeline"] = first_measured_timeline
        result["first_measured_timeline_layers"] = min(layers, 2)
    return result


def analyze(
    profile_dir: Path, mode: str, warmup: int, iterations: int,
    batch: int, misses: int, *, layers: int = 1,
    li_calls_per_layer: int = 1,
) -> dict[str, object]:
    tasks = read_tasks(profile_dir)
    all_starts = invocations(tasks, START_TOKENS[mode])
    all_sfas = invocations(tasks, SFA_TOKENS)
    all_moes = invocations(tasks, MOE_TOKENS)
    required = warmup + iterations
    start_members = layers * li_calls_per_layer
    sfa_members = layers
    if (len(all_starts) < required * start_members or
            len(all_sfas) < required * sfa_members):
        raise RuntimeError(
            f"msprof 调用数不足：start={len(all_starts)} sfa={len(all_sfas)} "
            f"required={required * start_members}/{required * sfa_members}"
        )
    starts = grouped_invocations(
        tasks, START_TOKENS[mode], required, start_members
    )
    sfas = grouped_invocations(tasks, SFA_TOKENS, required, sfa_members)
    graph_mode = (
        layers > 1 or li_calls_per_layer > 1
        or len(all_moes) >= required * layers
    )
    ends = (
        grouped_invocations(tasks, MOE_TOKENS, required, layers)
        if graph_mode else sfas
    )
    chain = []
    for step_starts, step_ends in zip(starts, ends):
        if step_ends[-1].end_us < step_starts[0].start_us:
            raise RuntimeError("msprof 中 SFA 结束时间早于链路开始时间")
        chain.append(step_ends[-1].end_us - step_starts[0].start_us)
    samples = chain[warmup : warmup + iterations]
    p50 = statistics.median(samples)
    p90 = percentile(samples, 0.90)
    has_remote_io = mode != "no_offload"
    payload_bytes = batch * misses * 656 if has_remote_io else 0
    result: dict[str, object] = {
        "chain_p50_us": p50,
        "chain_p90_us": p90,
        "chain_avg_us": statistics.mean(samples),
        "request_iops": round(batch * 1_000_000.0 / p50),
        "unique_iops": (
            round(batch * misses * 1_000_000.0 / p50)
            if has_remote_io else 0
        ),
        "effective_payload_GBps": payload_bytes / p50 / 1000.0,
        "samples": len(samples),
        "observed_start_calls": len(all_starts),
        "observed_sfa_calls": len(all_sfas),
    }
    result.update(stage_statistics(grouped_stage_samples(
        tasks, START_TOKENS[mode], warmup, iterations, start_members
    ), "start"))
    if graph_mode:
        io_members = layers * 2
        result.update(stage_statistics(grouped_stage_samples(
            tasks, IO_TOKENS, warmup, iterations, io_members
        ) if has_remote_io else [], "io"))
        result.update(stage_statistics(grouped_stage_samples(
            tasks, SCATTER_TOKENS, warmup, iterations, io_members
        ) if has_remote_io else [], "aiv_scatter"))
        for member in (0, 1):
            result.update(stage_statistics(grouped_ubatch_samples(
                tasks, IO_TOKENS, warmup, iterations, layers, member
            ) if has_remote_io else [], f"io_ubatch{member}"))
            result.update(stage_statistics(grouped_ubatch_samples(
                tasks, SCATTER_TOKENS, warmup, iterations, layers, member
            ) if has_remote_io else [], f"aiv_scatter_ubatch{member}"))
    elif mode == "li_cpu_du_implicit_dba":
        result.update(stage_statistics(
            paired_stage_samples(
                tasks, IO_TOKENS, warmup, iterations
            ), "io"
        ))
        result.update(stage_statistics(
            paired_stage_samples(
                tasks, IO_TOKENS, warmup, iterations, 0
            ), "io_ubatch0"
        ))
        result.update(stage_statistics(
            paired_stage_samples(
                tasks, IO_TOKENS, warmup, iterations, 1
            ), "io_ubatch1"
        ))
        result.update(stage_statistics(
            paired_stage_samples(
                tasks, SCATTER_TOKENS, warmup, iterations
            ), "aiv_scatter"
        ))
        result.update(stage_statistics(
            paired_stage_samples(
                tasks, SCATTER_TOKENS, warmup, iterations, 0
            ), "aiv_scatter_ubatch0"
        ))
        result.update(stage_statistics(
            paired_stage_samples(
                tasks, SCATTER_TOKENS, warmup, iterations, 1
            ), "aiv_scatter_ubatch1"
        ))
    else:
        result.update(stage_statistics(
            stage_samples(tasks, IO_TOKENS, warmup, iterations), "io"
        ))
        result.update(stage_statistics(
            stage_samples(
                tasks, SCATTER_TOKENS, warmup, iterations
            ), "aiv_scatter"
        ))
    result.update(stage_statistics(grouped_stage_samples(
        tasks, SFA_TOKENS, warmup, iterations, sfa_members
    ), "sfa"))
    result.update(stage_statistics(grouped_stage_samples(
        tasks, MOE_TOKENS, warmup, iterations, layers
    ) if graph_mode else [], "moe"))
    result.update(
        graphex_timeline_statistics(
            tasks, mode, warmup, iterations, layers, li_calls_per_layer
        ) if graph_mode else
        timeline_statistics(tasks, mode, warmup, iterations)
    )
    result.update(read_host_profile(profile_dir))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile_path", type=Path,
        help="msprof 输出目录，或直接指定 task_time_*.csv。",
    )
    parser.add_argument("--mode", choices=tuple(START_TOKENS), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--misses-per-request", type=int, required=True)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--li-calls-per-layer", type=int, default=1)
    parser.add_argument("--json", type=Path, help="可选：写入机器可读 JSON 报告。")
    args = parser.parse_args()
    result = analyze(
        args.profile_path, args.mode, args.warmup, args.iterations,
        args.bs, args.misses_per_request,
        layers=args.layers, li_calls_per_layer=args.li_calls_per_layer,
    )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        "REMOTE_OFFLOAD_MSPROF_RESULT "
        f"profile={args.profile_path} "
        + " ".join(f"{key}={value}" for key, value in result.items()),
        flush=True,
    )


if __name__ == "__main__":
    main()
