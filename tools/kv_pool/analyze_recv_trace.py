#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize receive traces without treating unknown dependencies as ready."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def quantiles(values, *, scale: float = 1e6, unit: str = "ms"):
    suffix = f"_{unit}" if unit else ""
    if not values:
        return {"count": 0, f"p50{suffix}": None, f"p95{suffix}": None, f"p99{suffix}": None}
    ordered = sorted(values)

    def percentile(fraction):
        position = (len(ordered) - 1) * fraction
        lo = int(position)
        hi = min(lo + 1, len(ordered) - 1)
        return (ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)) / scale

    return {"count": len(values), **{f"p{p}{suffix}": percentile(p / 100) for p in (50, 95, 99)}}


def _infer_stage_from_recheck(head_recheck):
    if not isinstance(head_recheck, dict):
        return "unknown"
    for name, value in head_recheck.items():
        if value is False and name not in ("has_payload", "transfer_enabled"):
            prefix = name.split(":", 1)[0]
            return f"{prefix}_wait"
    return "unknown"


def _finalize_hol_groups(groups):
    return {
        key: {
            "observations": stats["observations"],
            "head_tasks": len(stats["head_tasks"]),
            "ready_follower_tasks": len(stats["ready_follower_tasks"]),
            "observed_span_ms": stats["observed_span_ns"] / 1e6,
        }
        for key, stats in sorted(groups.items())
    }


def _new_hol_bucket():
    return {
        "observations": 0,
        "head_tasks": set(),
        "ready_follower_tasks": set(),
        "observed_span_ns": 0,
    }


def summarize(trace):
    """Aggregate per-task stage latencies, conservative HOL evidence, and resource peaks."""
    durations: dict[str, list[int]] = defaultdict(list)
    per_task: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    starts: dict[tuple[int, str], int] = {}
    task_types: dict[int, str] = {}
    active_wait_stage: dict[int, str] = {}
    previous_hol = None
    hol_intervals: list[int] = []
    hol_evidence: list[dict[str, Any]] = []
    hol_by_stage: dict[str, dict[str, Any]] = defaultdict(_new_hol_bucket)
    hol_by_task_type: dict[str, dict[str, Any]] = defaultdict(_new_hol_bucket)
    hol_send_queue_depths: list[int] = []
    unknown_samples = 0
    errors: list[dict[str, Any]] = []
    resource_peaks: dict[str, int | float] = {}
    for row in trace["events"]:
        task, name, timestamp = row["task_id"], row["event"], row["ts_ns"]
        if name == "resources":
            for key, value in row.items():
                if key not in ("task_id", "event", "ts_ns") and value is not None:
                    resource_peaks[key] = max(resource_peaks.get(key, 0), value)
        if name == "enqueue":
            starts[(task, "queue")] = timestamp
            task_types[task] = row.get("task_type", "layer_load")
        elif name == "dequeue":
            begin = starts.pop((task, "queue"), None)
            if begin is not None:
                durations["queue"].append(timestamp - begin)
                per_task["queue"][task] += timestamp - begin
        elif name.endswith("_begin") or name == "backend_submit":
            phase = "backend" if name == "backend_submit" else name.removesuffix("_begin")
            starts[(task, phase)] = timestamp
            if phase.endswith("_wait"):
                active_wait_stage[task] = phase
        elif name.endswith("_end") or name == "backend_complete" or name.endswith("_timeout"):
            phase = "backend" if name == "backend_complete" else name.removesuffix("_end").removesuffix("_timeout")
            begin = starts.pop((task, phase), None)
            if begin is not None:
                durations[phase].append(timestamp - begin)
                per_task[phase][task] += timestamp - begin
            if active_wait_stage.get(task) == phase:
                active_wait_stage.pop(task, None)
        if name in ("error", "observer_error", "probe_error", "backend_error", "metrics_error"):
            errors.append(row)
        if name == "readiness_sample":
            unknown_samples += int(any(value is None for _, deps in row["dependencies"] for value in deps.values()))
            followers = row["ready_followers"]
            if followers:
                # Consecutive samples are discrete observations, NOT proof
                # that readiness was uninterrupted between them.
                hol_evidence.append(row)
                interval_ns = 0
                if previous_hol is not None and previous_hol["task_id"] == task:
                    interval_ns = timestamp - previous_hol["ts_ns"]
                    hol_intervals.append(interval_ns)
                stage = active_wait_stage.get(task) or _infer_stage_from_recheck(row.get("head_recheck"))
                task_type = task_types.get(task, "unknown")
                for bucket in (hol_by_stage[stage], hol_by_task_type[task_type]):
                    bucket["observations"] += 1
                    bucket["head_tasks"].add(task)
                    bucket["ready_follower_tasks"].update(followers)
                    bucket["observed_span_ns"] += interval_ns
                depth = row.get("send_queue_depth")
                if depth is not None:
                    hol_send_queue_depths.append(depth)
                previous_hol = row
            else:
                previous_hol = None
        elif name in ("complete", "error", "cancelled", "dequeue") or name.endswith(("_begin", "_end", "_timeout")):
            previous_hol = None
            if name in ("complete", "error", "cancelled", "dequeue"):
                active_wait_stage.pop(task, None)
    return {
        "schema_version": trace["schema_version"],
        "rank_info": trace.get("rank_info", {}),
        "dropped": trace["dropped"],
        "stage_distributions": {name: quantiles(list(values.values())) for name, values in sorted(per_task.items())},
        "span_distributions": {name: quantiles(values) for name, values in sorted(durations.items())},
        "hol_positive_observations": len(hol_evidence),
        "hol_head_tasks": len({row["task_id"] for row in hol_evidence}),
        "hol_consecutive_sample_intervals": quantiles(hol_intervals),
        "hol_observed_span_ms": sum(hol_intervals) / 1e6,
        "hol_by_head_stage": _finalize_hol_groups(hol_by_stage),
        "hol_by_head_task_type": _finalize_hol_groups(hol_by_task_type),
        "send_queue_depth_at_hol": quantiles(hol_send_queue_depths, scale=1.0, unit=""),
        "hol_duration_definition": "Span between consecutive positive samples of the same head; gaps are unobserved.",
        "samples_with_unknown_dependencies": unknown_samples,
        "incomplete_spans": len(starts),
        "errors": errors,
        "resource_peaks": resource_peaks,
        "hol_evidence": hol_evidence,
    }


def _rank_sort_key(item):
    info = item["rank_info"]
    return (
        info.get("dp_rank", -1),
        info.get("pp_rank", -1),
        info.get("pcp_rank", -1),
        info.get("dcp_rank", -1),
        info.get("tp_rank", -1),
        info.get("channel", ""),
        item["source"],
    )


def summarize_ranks(named_traces):
    """Aggregate per-rank trace summaries to detect HOL clustering across ranks."""
    per_rank = []
    for source, trace in named_traces:
        summary = summarize(trace)
        per_rank.append(
            {
                "source": source,
                "rank_info": summary["rank_info"],
                "dropped": summary["dropped"],
                "hol_positive_observations": summary["hol_positive_observations"],
                "hol_head_tasks": summary["hol_head_tasks"],
                "hol_observed_span_ms": summary["hol_observed_span_ms"],
                "hol_by_head_stage": summary["hol_by_head_stage"],
                "hol_by_head_task_type": summary["hol_by_head_task_type"],
                "send_queue_depth_at_hol": summary["send_queue_depth_at_hol"],
                "stage_distributions": summary["stage_distributions"],
                "samples_with_unknown_dependencies": summary["samples_with_unknown_dependencies"],
                "incomplete_spans": summary["incomplete_spans"],
                "errors_count": len(summary["errors"]),
                "resource_peaks": summary["resource_peaks"],
            }
        )
    per_rank.sort(key=_rank_sort_key)
    return {
        "rank_count": len(per_rank),
        "total_dropped": sum(item["dropped"] for item in per_rank),
        "ranks_with_hol": sum(1 for item in per_rank if item["hol_positive_observations"] > 0),
        "total_hol_positive_observations": sum(item["hol_positive_observations"] for item in per_rank),
        "max_rank_hol_positive_observations": max((item["hol_positive_observations"] for item in per_rank), default=0),
        "total_hol_observed_span_ms": sum(item["hol_observed_span_ms"] for item in per_rank),
        "max_rank_hol_observed_span_ms": max((item["hol_observed_span_ms"] for item in per_rank), default=0.0),
        "hol_duration_definition": "Span between consecutive positive samples of the same head; gaps are unobserved.",
        "per_rank": per_rank,
    }


def _collect_trace_files(inputs, output_path: Path):
    resolved_output = output_path.resolve()
    traces = []
    for path in inputs:
        if path.is_dir():
            for candidate in sorted(p for p in path.glob("*.json") if p.is_file()):
                if candidate.resolve() == resolved_output:
                    continue
                payload = json.loads(candidate.read_text())
                if isinstance(payload, dict) and "events" in payload and "schema_version" in payload:
                    traces.append((str(candidate), payload))
        else:
            traces.append((str(path), json.loads(path.read_text())))
    return traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="One trace file, multiple trace files, or a directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.traces) == 1 and args.traces[0].is_file():
        result = summarize(json.loads(args.traces[0].read_text()))
    else:
        result = summarize_ranks(_collect_trace_files(args.traces, args.output))
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
