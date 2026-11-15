#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extract pasteable decode-profile diagnostics using only the standard library.

Run: python -m tools.summarize_vq2a8_decode_profile BASE_DIR [VQ_DIR ...]
Inputs are read-only. Missing optional files remain visible in the report.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_TOP = 20
DEFAULT_TRACE_MIB = 64
MAX_CELL_CHARS = 350
SUMMARY_LIMIT_BYTES = 16 * 1024**2
FOCUS_NAMES = (
    "fill",
    "dynamicmxquant",
    "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz",
    "MixedW2W4GroupedMatmulSwigluQuantDownWeightNz",
    "finish_full_ffn",
    "moeinitrouting",
    "groupedmatmul",
    "swiglugroupquant",
    "hccl",
    "hcom",
)
HOST_NAMES = ("graph", "synchronize", "_local_scalar_dense", "profilerstep")


def compact(value, limit=MAX_CELL_CHARS):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def normalize(name):
    return name.lower().replace(" ", "").replace("μ", "u").replace("µ", "u").replace("_", "")


def column(fields, *names):
    normalized = {normalize(field): field for field in fields}
    return next((normalized[normalize(name)] for name in names if normalize(name) in normalized), None)


def time_column(fields, *names):
    """Only convert explicitly identified time units; never guess an unknown schema."""
    for name in names:
        for unit, multiplier in (("us", 1.0), ("ms", 1000.0), ("ns", 0.001)):
            key = column(fields, f"{name}({unit})")
            if key is not None:
                return key, multiplier
    return None, 1.0


def number(value):
    try:
        value = float(str(value).replace(",", "").strip())
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def read_csv(path):
    if not path.is_file():
        print(f"MISSING: {path.name}")
        return [], []
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames or []
            if not fields or len(set(fields)) != len(fields):
                raise ValueError("empty or duplicate CSV headers")
            rows = list(reader)
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise ValueError("CSV row width does not match headers")
        return fields, rows
    except (OSError, UnicodeError, ValueError, csv.Error) as error:
        print(f"INVALID {path.name}: {error}")
        return [], []


def show_rows(title, rows, top):
    print(f"{title}: total={len(rows)}, shown={min(top, len(rows))}, omitted={max(0, len(rows) - top)}")
    for row in rows[:top]:
        print("  " + compact(row, limit=1600))


def relevant_fields(row):
    identifiers = (
        "name",
        "opname",
        "kernelname",
        "type",
        "optype",
        "coretype",
        "acceleratorcore",
        "deviceid",
        "streamid",
        "taskid",
        "inputshapes",
        "outputshapes",
        "inputdatatypes",
    )
    return {
        key: value if len(value) <= MAX_CELL_CHARS else value[:MAX_CELL_CHARS] + " ...[truncated]"
        for key, value in row.items()
        if normalize(key) in identifiers
        or any(part in normalize(key) for part in ("time", "duration", "count"))
        or normalize(key) in ("aicmacratio", "aicmte2ratio", "aivvecratio", "aivmte2ratio", "cubeutilization(%)")
    }


def positions(snapshot):
    if not isinstance(snapshot, dict):
        return None
    counts = Counter(
        (row.get("prompt_tokens"), row.get("computed_tokens"), row.get("output_tokens"))
        for row in snapshot.values()
        if isinstance(row, dict)
    )
    return [{"prompt_computed_output": key, "requests": count} for key, count in sorted(counts.items(), key=str)]


def single_step_counts(summary):
    before, after = summary.get("before"), summary.get("after")
    if not isinstance(before, dict) or not isinstance(after, dict) or not before:
        return "unknown: missing token snapshots"
    if set(before) != set(after) or len(before) != summary.get("actual_batch_size"):
        return "INVALID: request IDs/batch do not match"
    for key, item in before.items():
        other = after[key]
        if not isinstance(item, dict) or not isinstance(other, dict):
            return "INVALID: malformed token snapshot"
        for field in ("computed_tokens", "output_tokens"):
            old, new = item.get(field), other.get(field)
            if type(old) is not int or type(new) is not int or new != old + 1:
                return "INVALID: not exactly one token per request"
    return "verified from summary snapshots (not a trace-content certification)"


def read_summary(root, top):
    path = root / "summary.json"
    if path.stat().st_size > SUMMARY_LIMIT_BYTES:
        raise ValueError("summary.json exceeds 16 MiB")
    summary = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(summary, dict):
        raise ValueError("summary.json must contain an object")
    keys = (
        "status",
        "error",
        "capture_status",
        "analysis_status",
        "variant",
        "revision",
        "devices",
        "requested_batch_size",
        "actual_batch_size",
        "input_tokens",
        "warmup_decode_steps",
        "captured_decode_steps",
        "prompt_token_ids_sha256",
        "versions",
    )
    print("SUMMARY: " + compact({key: summary.get(key) for key in keys}, limit=6000))
    print("ENGINE_OPTIONS: " + compact(summary.get("engine_options", {}), limit=12000))
    print("ENVIRONMENT: " + compact(summary.get("environment", {}), limit=4000))
    print("TOKEN_CHECK: " + single_step_counts(summary))
    for phase in ("before", "after"):
        show_rows(f"{phase} token positions", positions(summary.get(phase)) or [], top)
    if summary.get("status") != "complete" or summary.get("captured_decode_steps") != 1:
        print("WARNING: source run is not a completed single-step capture; results are diagnostic only")
    return summary


def op_statistics(output, top):
    fields, rows = read_csv(output / "op_statistic.csv")
    name = column(fields, "OP Type", "Type")
    core = column(fields, "Core Type", "Accelerator Core")
    device = column(fields, "Device_id", "Device ID")
    count = column(fields, "Count")
    duration, scale = time_column(fields, "Total Time", "Total Duration")
    if not rows:
        return
    if not name or not duration or not count:
        print("UNKNOWN op_statistic schema: " + compact(fields, limit=2400))
        show_rows("Unsorted op samples", rows, top)
        return
    groups = defaultdict(lambda: [0, 0.0])
    invalid = 0
    for row in rows:
        calls, time = number(row[count]), number(row[duration])
        if calls is None or calls < 0 or not calls.is_integer() or time is None or time < 0:
            invalid += 1
            continue
        key = (row.get(device, "unknown"), row[name], row.get(core, "unknown"))
        groups[key][0] += int(calls)
        groups[key][1] += time * scale
    totals = sorted(groups.items(), key=lambda item: item[1][1], reverse=True)
    print(
        f"OP_ALL_ROWS: read={len(rows)}, invalid={invalid}, cumulative_task_us={sum(v[1] for v in groups.values()):.3f}"
    )
    print("Task durations are cumulative across tasks/streams, NOT wall time or TPOT.")
    show_rows(
        "Operator totals sorted by cumulative task time",
        [
            {
                "device": key[0],
                "type": key[1],
                "core": key[2],
                "count": value[0],
                "total_us": round(value[1], 3),
                "avg_us": round(value[1] / value[0], 3) if value[0] else None,
            }
            for key, value in totals
        ],
        top,
    )


def interval_summary(intervals, top):
    """Union/gaps of selected events, and time with at least two distinct streams active."""
    if not intervals:
        print("INTERVALS: unavailable (no valid timestamp/duration/stream rows)")
        return
    intervals = sorted(intervals, key=lambda row: (row[0], row[1]))
    segments, points = [], []
    for start, end, stream, name in intervals:
        points.extend(((start, stream, 1), (end, stream, -1)))
        if not segments or start > segments[-1][1]:
            segments.append([start, end, name, name])
        elif end > segments[-1][1]:
            segments[-1][1], segments[-1][3] = end, name
    active = Counter()
    previous = points[0][0]
    overlap = 0.0
    for timestamp, stream, delta in sorted(points):
        if sum(value > 0 for value in active.values()) >= 2:
            overlap += timestamp - previous
        active[stream] += delta
        previous = timestamp
    window_start, window_end = segments[0][0], segments[-1][1]
    busy = sum(end - start for start, end, *_ in segments)
    print(
        "INTERVALS: "
        + compact(
            {
                "events": len(intervals),
                "streams": len({row[2] for row in intervals}),
                "window_start_us": window_start,
                "window_end_us": window_end,
                "window_span_us": window_end - window_start,
                "selected_union_us": busy,
                "multi_stream_overlap_us": overlap,
                "internal_gap_us": window_end - window_start - busy,
            },
            limit=2000,
        )
    )
    print(
        "Window=first selected task start through last selected task end; gaps omit unselected work, not proven idle."
    )
    print("Overlap=wall duration with >=2 selected streams active; not specifically compute/communication overlap.")
    gaps = [
        {
            "start_offset_us": left[1] - window_start,
            "duration_us": right[0] - left[1],
            "previous_task": left[3],
            "next_task": right[2],
        }
        for left, right in zip(segments, segments[1:])
    ]
    show_rows("Longest internal gaps", sorted(gaps, key=lambda row: row["duration_us"], reverse=True), top)


def kernel_details(output, top):
    fields, rows = read_csv(output / "kernel_details.csv")
    if not rows:
        return
    print("KERNEL_FIELDS: " + compact(fields, limit=4000))
    name = column(fields, "Name", "Op Name", "Kernel Name")
    kind = column(fields, "Type", "OP Type")
    duration, scale = time_column(fields, "Duration", "Task Duration")
    start, start_scale = time_column(fields, "Start Time", "Task Start Time")
    stream = column(fields, "Stream ID", "Stream Id")
    device = column(fields, "Device_id", "Device ID")
    selected, intervals, focus_totals = [], defaultdict(list), defaultdict(lambda: [0, 0.0])
    invalid_intervals = 0
    for row in rows:
        label = " ".join(row.get(key, "") for key in (name, kind) if key)
        value = number(row.get(duration))
        if any(pattern in label.lower() for pattern in FOCUS_NAMES):
            key = (row.get(device, "unknown"), row.get(kind) or row.get(name) or "unknown")
            selected.append((value * scale if value is not None else -1, key, relevant_fields(row)))
            focus_totals[key][0] += 1
            if value is not None and value >= 0:
                focus_totals[key][1] += value * scale
        timestamp = number(row.get(start))
        if value is not None and value > 0 and timestamp is not None and stream and row[stream]:
            intervals[row.get(device, "unspecified")].append(
                (timestamp * start_scale, timestamp * start_scale + value * scale, row[stream], label)
            )
        else:
            invalid_intervals += 1
    print(f"KERNEL_TIME_FIELD: {duration or 'unknown'}, interval_rows_excluded={invalid_intervals}")
    show_rows(
        "Focus kernel cumulative totals",
        [
            {"device": key[0], "type_or_name": key[1], "rows": value[0], "valid_duration_us_sum": round(value[1], 3)}
            for key, value in sorted(focus_totals.items(), key=lambda item: item[1][1], reverse=True)
        ],
        top,
    )
    # Keep one representative of each type before adding repeated slow kernels.
    # Otherwise 43 FFN tasks can hide every Fill/quantization/routing shape.
    representatives, extra, seen = [], [], set()
    for _, key, row in sorted(selected, key=lambda item: item[0], reverse=True):
        (extra if key in seen else representatives).append(row)
        seen.add(key)
    show_rows(
        "Focus kernel samples (one per device/type first, then duration; no source attribution)",
        representatives + extra,
        top,
    )
    if not device:
        print("KERNEL_CSV_INTERVALS unavailable: no device column, refusing to assume all tasks belong to one device")
    for device_id, device_intervals in intervals.items() if device else []:
        if not device_id:
            print("KERNEL_CSV_INTERVALS skipped: rows with empty device ID")
            continue
        print(f"KERNEL_CSV_INTERVALS device={device_id}: all valid kernel_details rows for this device")
        interval_summary(device_intervals, top)


def host_statistics(output, filename, top):
    fields, rows = read_csv(output / filename)
    if not rows:
        return
    duration, _ = time_column(
        fields, "Host Self Duration", "Host Self Time", "Total Time", "Duration", "Host Total Duration"
    )
    if duration:
        rows.sort(
            key=lambda row: number(row.get(duration)) if number(row.get(duration)) is not None else -1, reverse=True
        )
    print(f"{filename} SORT_FIELD: {duration or 'unknown; original order'}")
    show_rows(filename, [relevant_fields(row) or row for row in rows], top)
    print("Host API durations may include queued device work and nested calls; not additive extra latency.")


def trace_summary(output, top, max_bytes):
    path = output / "trace_view.json"
    if not path.is_file():
        print("MISSING: trace_view.json")
        return
    if path.stat().st_size > max_bytes:
        print(f"TRACE_SKIPPED: {path.stat().st_size} bytes exceeds --max-trace-mib; file was not loaded")
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        events = data.get("traceEvents") if isinstance(data, dict) else data
        if not isinstance(events, list):
            raise ValueError("expected a traceEvents list")
    except (OSError, UnicodeError, ValueError) as error:
        print(f"INVALID trace_view.json: {error}")
        return
    devices = set()
    categories = Counter()
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("ph") == "M":
            args = event.get("args") or {}
            if not isinstance(args, dict) or not isinstance(event.get("pid"), (str, int)):
                continue
            if str(args.get("name", "")).startswith("Ascend Hardware") or str(args.get("labels", "")).startswith("NPU"):
                devices.add(event.get("pid"))
        categories[str(event.get("cat", ""))] += 1
    kernels, controls = defaultdict(list), []
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X" or not isinstance(event.get("pid"), (str, int)):
            continue
        timestamp, duration = number(event.get("ts")), number(event.get("dur"))
        if timestamp is None or duration is None or duration <= 0:
            continue
        name = str(event.get("name", ""))
        if event.get("pid") in devices and event.get("cat") == "kernel" and "tid" in event:
            kernels[event["pid"]].append((timestamp, timestamp + duration, str(event["tid"]), name))
        elif event.get("pid") not in devices and any(pattern in name.lower() for pattern in HOST_NAMES):
            controls.append(
                {
                    "name": name,
                    "ts_us": timestamp,
                    "duration_us": duration,
                    "pid": event.get("pid"),
                    "tid": event.get("tid"),
                }
            )
    print("TRACE: only ph=X/cat=kernel events on explicit NPU/Ascend Hardware processes; other categories excluded")
    if not kernels:
        print("TRACE_KERNELS_UNAVAILABLE: no recognized device kernel events; categories=" + compact(dict(categories)))
    for pid, intervals in kernels.items():
        print(f"TRACE_DEVICE_PID={pid}")
        interval_summary(intervals, top)
    show_rows(
        "Host graph/sync/scalar/profiler controls", sorted(controls, key=lambda r: r["duration_us"], reverse=True), top
    )


def flatten_options(value, prefix=""):
    if not isinstance(value, dict):
        return {prefix: value}
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        result.update(flatten_options(item, name) if isinstance(item, dict) and item else {name: item})
    return result


def configuration_differences(summaries, top):
    if len(summaries) < 2:
        return
    root, first = summaries[0]
    print(f"\nCONFIGURATION COMPARISON: reference={root}")
    for other_root, other in summaries[1:]:
        print(f"Against {other_root}")
        for key in ("actual_batch_size", "input_tokens", "warmup_decode_steps", "prompt_token_ids_sha256", "devices"):
            left, right = first.get(key), other.get(key)
            print(
                f"  {key}: {'MATCH' if left is not None and left == right else 'DIFFERENT/UNKNOWN'}"
                f" {compact(left)} -> {compact(right)}"
            )
        left, right = first.get("engine_options", {}), other.get("engine_options", {})
        if not isinstance(left, dict) or not isinstance(right, dict):
            print("INVALID engine_options; cannot compare")
            continue
        left, right = flatten_options(left), flatten_options(right)
        differences = [
            {"option": key, "reference": left.get(key, "<missing>"), "other": right.get(key, "<missing>")}
            for key in sorted(set(left) | set(right))
            if key not in left or key not in right or left[key] != right[key]
        ]
        show_rows("All engine option differences (not limited by --top)", differences, len(differences))
        before_equal = positions(first.get("before")) == positions(other.get("before"))
        print(f"  before_token_position_histogram_equal={before_equal} (missing snapshots are not verification)")
        print("Equal prompts/counts do not prove identical generated tokens, hidden states or expert routes.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+", help="Profile run directories containing summary.json")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP, help="Maximum rows per ranked section (default: 20)")
    parser.add_argument("--trace", action="store_true", help="Also inspect bounded trace_view.json files")
    parser.add_argument(
        "--max-trace-mib", type=int, default=DEFAULT_TRACE_MIB, help="Per-trace file-size limit (default: 64)"
    )
    args = parser.parse_args(argv)
    if args.top < 1 or args.max_trace_mib < 1:
        parser.error("--top and --max-trace-mib must be positive")
    print("DECODE PROFILE TEXT REPORT: per-rank task statistics; cumulative durations are NOT wall time or TPOT")
    summaries, failed = [], False
    for root in args.directories:
        print(f"\n========== {root} ==========")
        try:
            summary = read_summary(root, args.top)
            summaries.append((root, summary))
        except (OSError, UnicodeError, ValueError) as error:
            print(f"INVALID INPUT: {error}")
            failed = True
            continue
        outputs = sorted(path for path in (root / "traces").rglob("ASCEND_PROFILER_OUTPUT") if path.is_dir())
        options = summary.get("engine_options", {})
        expected = options.get("tensor_parallel_size") if isinstance(options, dict) else None
        print(f"RANK_OUTPUTS: found={len(outputs)}, expected_TP={expected}")
        if not outputs or (isinstance(expected, int) and len(outputs) != expected):
            print("WARNING: missing/unexpected rank outputs; do not treat this as a complete comparison")
        for output in outputs:
            print(f"\n--- {output.parent.name} ---")
            op_statistics(output, args.top)
            _, steps = read_csv(output / "step_trace_time.csv")
            show_rows("Step times as exported (torch_npu 2.10 CSV uses us)", steps, args.top)
            kernel_details(output, args.top)
            for filename in ("operator_details.csv", "api_statistic.csv"):
                host_statistics(output, filename, args.top)
            if args.trace:
                trace_summary(output, args.top, args.max_trace_mib * 1024**2)
        if not args.trace:
            print("TRACE_NOT_READ: use --trace for optional timeline diagnostics")
    configuration_differences(summaries, args.top)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
