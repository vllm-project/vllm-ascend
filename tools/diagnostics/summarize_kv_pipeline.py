#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Join local execution, save generation and request/job IDs without NPU access."""

from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path


def elapsed(begin, end):
    return (end["mono_ns"] - begin["mono_ns"]) / 1e6


def save_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def analyze_file(path):
    """Join one process by span parentage and FIFO save-job ownership.

    Each worker has its own ID namespace. Keep nested phases separate, and
    report incomplete records rather than guessing cross-rank step alignment.
    """
    rows, malformed = [], 0
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or "event" not in row:
                raise ValueError("not a trace record")
            rows.append(row)
        except (ValueError, TypeError):
            malformed += 1
    if not rows:
        return dict(
            malformed=malformed,
            worker_dp=None,
            expected_dp=0,
            dropped=0,
            executions=[],
            batches=[],
            jobs=[],
            lookups=[],
            status=[],
            transfers=[],
            loads=[],
            incomplete=0,
            orphan_jobs=0,
            admissions=[],
            admission_windows=[],
            worker_coverage=None,
        )
    session = next((r for r in rows if r["event"] == "session"), rows[0])
    identity = {key: session.get(key) for key in ["host", "pid", "role", "dp", "tp", "pcp", "pp"]}
    identity["file"] = path.name
    begins = {r["span"]: r for r in rows if r["event"] == "begin"}
    ends = {r["span"]: r for r in rows if r["event"] == "end"}
    spans = {
        key: dict(begin=begin, end=ends[key], ms=elapsed(begin, ends[key]))
        for key, begin in begins.items()
        if key in ends
    }
    by_execution = collections.defaultdict(list)
    children_by_parent = collections.defaultdict(list)
    events_by_parent = collections.defaultdict(list)
    for row in rows:
        events_by_parent[row.get("parent")].append(row)
    for span in spans.values():
        by_execution[span["begin"].get("execution")].append(span)
        children_by_parent[span["begin"].get("parent_span")].append(span)

    def descendants(parent):
        pending, result, seen = [parent], [], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            children = children_by_parent[current]
            result.extend(children)
            pending.extend(s["begin"]["span"] for s in children)
        return result

    def descendant(span, parent):
        seen = set()
        current = span["begin"].get("parent_span")
        while current is not None and current not in seen:
            if current == parent:
                return True
            seen.add(current)
            current = begins.get(current, {}).get("parent_span")
        return False

    enqueues = [r for r in rows if r["event"] == "save_batch_enqueue"]
    owners = collections.defaultdict(collections.deque)
    for event in sorted(enqueues, key=lambda r: r["mono_ns"]):
        for job in event["jobs"]:
            owners[job["request"], job["job"]].append(event)
    jobs, batch_jobs = [], collections.defaultdict(list)
    orphan_jobs = 0
    for key, span in sorted(spans.items(), key=lambda item: item[1]["begin"]["mono_ns"]):
        begin = span["begin"]
        if begin["phase"] != "save_request":
            continue
        queue = owners[begin["request"], begin["job"]]
        event = queue.popleft() if queue and queue[0]["mono_ns"] <= begin["mono_ns"] else None
        if event is None:
            orphan_jobs += 1
        children = descendants(key)
        puts = [s for s in children if s["begin"]["phase"] == "backend_put"]
        waits = [s for s in children if s["begin"]["phase"] == "save_event_wait"]
        row = dict(
            **identity,
            request=begin["request"],
            job=begin["job"],
            batch=event["batch"] if event else None,
            execution=event.get("execution") if event else None,
            queue_ms=elapsed(event, begin) if event else None,
            request_host_ms=span["ms"],
            event_wait_ms=sum(s["ms"] for s in waits),
            put_calls=len(puts),
            put_ms=sum(s["ms"] for s in puts),
            put_bytes=sum(s["begin"].get("bytes") or 0 for s in puts),
            keys=sum(s["begin"].get("keys", 0) for s in puts),
            put_last_end_mono=max((s["end"]["mono_ns"] for s in puts), default=None),
            error=span["end"].get("error"),
        )
        jobs.append(row)
        if event:
            batch_jobs[event["batch"]].append(row)
    signals = {s["begin"].get("batch"): s for s in spans.values() if s["begin"]["phase"] == "save_batch_signal"}
    fences = {s["begin"].get("batch"): s for s in spans.values() if s["begin"]["phase"] == "save_fence_wait"}
    batches = []
    for event in enqueues:
        batch = event["batch"]
        jj = batch_jobs[batch]
        signal, fence = signals.get(batch), fences.get(batch)
        last_put = max((j["put_last_end_mono"] for j in jj if j["put_last_end_mono"] is not None), default=None)
        wake_ms = None
        if signal and fence and fence["begin"]["mono_ns"] <= signal["begin"]["mono_ns"] <= fence["end"]["mono_ns"]:
            wake_ms = elapsed(signal["begin"], fence["end"])
        batches.append(
            dict(
                **identity,
                batch=batch,
                enqueue_execution=event.get("execution"),
                fence_execution=fence["begin"].get("execution") if fence else None,
                expected_jobs=len(event["jobs"]),
                observed_jobs=len(jj),
                queue_max_ms=max((j["queue_ms"] for j in jj), default=None),
                event_wait_ms=sum(j["event_wait_ms"] for j in jj),
                put_ms=sum(j["put_ms"] for j in jj),
                put_bytes=sum(j["put_bytes"] for j in jj),
                put_calls=sum(j["put_calls"] for j in jj),
                put_to_signal_ms=(signal["begin"]["mono_ns"] - last_put) / 1e6 if signal and last_put else None,
                fence_wait_ms=fence["ms"] if fence else None,
                signal_to_main_return_ms=wake_ms,
                complete=bool(signal and len(jj) == len(event["jobs"])),
            )
        )
    executions, status = [], []
    for key, span in spans.items():
        begin = span["begin"]
        if begin["phase"] != "execute_model":
            continue
        execution = begin["execution"]
        selected = by_execution[execution]
        dispatch_ids = {s["begin"]["span"] for s in selected if s["begin"]["phase"] == "dp_dispatch"}
        reductions = [
            s
            for s in selected
            if s["begin"]["phase"] == "cpu_all_reduce" and any(descendant(s, i) for i in dispatch_ids)
        ]
        waits = [s for s in selected if s["begin"]["phase"] == "save_fence_wait"]
        first_reduce = min((s["begin"]["mono_ns"] for s in reductions), default=None)
        last_wait = max((s["end"]["mono_ns"] for s in waits), default=None)
        executions.append(
            dict(
                **identity,
                execution=execution,
                dummy=begin.get("dummy"),
                profile=begin.get("profile"),
                scheduler_step=begin.get("scheduler_step"),
                scheduled_reqs=begin.get("scheduled_reqs"),
                scheduled_tokens=begin.get("scheduled_tokens"),
                execute_host_ms=span["ms"],
                sample_host_ms=sum(s["ms"] for s in selected if s["begin"]["phase"] == "sample_tokens"),
                save_fence_ms=sum(s["ms"] for s in waits),
                padding_cpu_reduce_ms=sum(s["ms"] for s in reductions),
                dispatch_host_ms=sum(s["ms"] for s in selected if s["begin"]["phase"] == "dp_dispatch"),
                metadata_host_ms=sum(s["ms"] for s in selected if s["begin"]["phase"] == "metadata_prepare"),
                replay_sync_host_ms=sum(s["ms"] for s in selected if s["begin"]["phase"] == "replay_dp_sync"),
                save_exit_to_padding_enter_ms=(first_reduce - last_wait) / 1e6
                if first_reduce is not None and last_wait is not None
                else None,
            )
        )
        for reduction in reductions:
            b = reduction["begin"]
            result = next(
                (r.get("output") for r in events_by_parent[b["span"]] if r["event"] == "cpu_reduce_result"), None
            )
            status.append(
                dict(
                    **identity,
                    execution=execution,
                    enter_wall_ns=b["wall_ns"],
                    exit_wall_ns=reduction["end"]["wall_ns"],
                    members=b.get("members"),
                    input=b.get("input"),
                    output=result,
                )
            )
    lookups = []
    for key, span in spans.items():
        b = span["begin"]
        if b["phase"] == "external_lookup":
            events = events_by_parent[key]
            hit = next((r.get("hit_tokens") for r in events if r["event"] == "lookup_hit"), None)
            result = next((r for r in events if r["event"] == "lookup_result"), {})
            lookups.append(
                dict(
                    **identity,
                    request=b.get("request"),
                    lookup_ms=span["ms"],
                    enabled=b.get("lookup_enabled"),
                    local_computed=b.get("local_computed"),
                    hit_tokens=hit,
                    external_to_allocate=result.get("external_to_allocate"),
                    load_async=result.get("load_async"),
                )
            )
    transfers, loads = [], []
    for span_id, span in spans.items():
        b = span["begin"]
        if b["phase"] in ("backend_get", "backend_put"):
            group = None
            parent = b.get("parent_span")
            seen = set()
            while parent is not None and parent not in seen:
                seen.add(parent)
                ancestor = begins.get(parent, {})
                if ancestor.get("phase") == "save_group_put":
                    group = ancestor.get("group")
                    break
                parent = ancestor.get("parent_span")
            result = next((r for r in events_by_parent[span_id] if r["event"] == "backend_io_result"), {})
            transfers.append(
                dict(
                    **identity,
                    execution=b.get("execution"),
                    request=b.get("request"),
                    job=b.get("job"),
                    operation=b["phase"],
                    group=group,
                    keys=b.get("keys"),
                    bytes=b.get("bytes"),
                    host_ms=span["ms"],
                    returned_none=result.get("returned_none"),
                    scalar_result=result.get("scalar_result"),
                    success_keys=result.get("success_keys"),
                    error=span["end"].get("error"),
                )
            )
        if b["phase"] == "store_load":
            for plan in b.get("plans") or [{}]:
                loads.append(
                    dict(
                        **identity,
                        execution=b.get("execution"),
                        requests=b.get("requests"),
                        load_async=b.get("load_async"),
                        **plan,
                    )
                )
    admissions = [
        dict(**identity, **{k: v for k, v in r.items() if k not in identity})
        for r in rows
        if r["event"] == "scheduler_step"
    ]
    admission_windows = [r for r in rows if r["event"] == "scheduler_summary"]
    return dict(
        admissions=admissions,
        admission_windows=admission_windows,
        executions=executions,
        batches=batches,
        jobs=jobs,
        lookups=lookups,
        status=status,
        transfers=transfers,
        loads=loads,
        worker_dp=session.get("dp") if session.get("role") == "worker" else None,
        expected_dp=session.get("dp_size", 0),
        malformed=malformed,
        dropped=max((r.get("dropped", 0) for r in rows), default=0),
        incomplete=len(set(begins) - set(ends)),
        orphan_jobs=orphan_jobs,
        worker_coverage=(
            dict(
                **identity,
                trace_source=session.get("trace_source", "unknown"),
                kv_transfer_configured=session.get("kv_transfer_configured"),
                store_io_coverage={"ascend_store": "enabled", "runner": "not_attached"}.get(
                    session.get("trace_source"), "unknown"
                ),
                execution_rows=len(executions),
                padding_records=len(status),
            )
            if session.get("role") == "worker"
            else None
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted({p.resolve() for item in args.paths for p in ([item] if item.is_file() else item.rglob("*.jsonl"))})
    result = [analyze_file(p) for p in files]
    args.output.mkdir(parents=True, exist_ok=True)
    admission_index = {r["scheduler_step"]: r for x in result for r in x["admissions"]}
    joined = 0
    for item in result:
        for execution in item["executions"]:
            admission = admission_index.get(execution.get("scheduler_step"))
            if admission is not None:
                joined += 1
                for key in (
                    "running",
                    "waiting",
                    "kv_holding_waiting",
                    "async_kv_waiting",
                    "token_budget",
                    "branch_reasons",
                ):
                    execution["admission_" + key] = admission.get(key)
    save_csv(args.output / "admission_steps.csv", [r for x in result for r in x["admissions"]])
    (args.output / "admission_windows.json").write_text(
        json.dumps([r for x in result for r in x["admission_windows"]], indent=2) + "\n"
    )
    for key in ["executions", "batches", "jobs", "lookups", "transfers", "loads"]:
        save_csv(args.output / (key + ".csv"), [r for x in result for r in x[key]])
    (args.output / "padding_status.json").write_text(
        json.dumps([r for x in result for r in x["status"]], indent=2) + "\n"
    )
    observed = sorted({r["worker_dp"] for r in result if r["worker_dp"] is not None})
    active = sorted({r["worker_dp"] for r in result if r["worker_dp"] is not None and r["executions"]})
    padding = sorted({r["worker_dp"] for r in result if r["worker_dp"] is not None and r["status"]})
    expected = max((r["expected_dp"] for r in result), default=0)
    summary = dict(
        files=len(files),
        observed_worker_dp=observed,
        missing_worker_dp=sorted(set(range(expected)) - set(observed)),
        active_worker_dp=active,
        missing_active_worker_dp=sorted(set(range(expected)) - set(active)),
        worker_dp_with_padding_records=padding,
        worker_coverage=[r["worker_coverage"] for r in result if r["worker_coverage"] is not None],
        dropped=sum(r["dropped"] for r in result),
        malformed=sum(r["malformed"] for r in result),
        incomplete_spans=sum(r["incomplete"] for r in result),
        orphan_jobs=sum(r["orphan_jobs"] for r in result),
        execution_rows=sum(len(r["executions"]) for r in result),
        admission_step_rows=sum(len(r["admissions"]) for r in result),
        worker_executions_joined_to_admission=joined,
        batch_rows=sum(len(r["batches"]) for r in result),
        backend_get_calls=sum(sum(t["operation"] == "backend_get" for t in r["transfers"]) for r in result),
        backend_put_calls=sum(sum(t["operation"] == "backend_put" for t in r["transfers"]) for r in result),
        limits=[
            "Host phase durations are not Device idle gaps.",
            "Replay synchronization is nested in metadata; do not add nested durations.",
            "Local execution counters alone do not align collective rounds across ranks.",
            "Cross-host wall times require clock alignment; monotonic times are process-local across hosts.",
            "Store GET/PUT zeros do not describe local HBM KV access. Check worker_coverage.store_io_coverage.",
            "DP coverage alone does not establish complete TP/PCP/PP coverage; inspect worker_coverage.",
        ],
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
