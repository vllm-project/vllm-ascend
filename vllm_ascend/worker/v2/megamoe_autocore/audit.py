# SPDX-License-Identifier: Apache-2.0
"""Offline utilities. Replay coordinator events, never infer decisions from TPS."""

import argparse
import json
from collections import Counter, deque
from dataclasses import fields, replace
from itertools import zip_longest
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import fmean

from .config import Config
from .consensus import ProtocolError, core_mask, validate_startup
from .controller import Controller, Sample, _positive


def align_ranks(records):
    """Yield (step_id, max_device_us, slow_rank) from step-major rank logs."""
    step, values, epoch = None, {}, None
    for row in records:
        sid, rank, us = row["step_id"], row["rank"], row["device_step_us"]
        key = tuple(row[k] for k in ("group_epoch", "graph_epoch", "graph_id", "policy_epoch", "cores"))
        if step is None:
            step = sid
        if not values:
            epoch = key
        if (
            sid != step
            or rank not in range(16)
            or rank in values
            or key != epoch
            or not row.get("valid", True)
            or us is None
            or not isfinite(us)
            or us <= 0
        ):
            raise ValueError(f"invalid EP16 sample at step {sid}, rank {rank}")
        values[rank] = us
        if len(values) == 16:
            slow = max(range(16), key=values.get)
            yield step, values[slow], slow
            step += 1
            values.clear()
    if values:
        raise ValueError(f"incomplete EP16 step {step}")


def noise_p95(steps_us, fast_window_steps=8, transition_steps=2):
    """Nearest-rank P95 from independent paired same-core windows of one run/bucket."""
    if fast_window_steps < 1 or transition_steps < 0:
        raise ValueError("invalid timing window")
    arm = fast_window_steps + transition_steps
    values = list(steps_us)
    if any(not isfinite(us) or us <= 0 for us in values):
        raise ValueError("invalid timing")
    ratios = []
    for offset in range(0, len(values) - 2 * arm + 1, 2 * arm):
        x = fmean(values[offset + transition_steps : offset + arm])
        y = fmean(values[offset + arm + transition_steps : offset + 2 * arm])
        ratios.append(abs(x - y) / ((x + y) / 2))
    if len(ratios) < 20:
        raise ValueError("need at least 20 independent paired windows for P95")
    return sorted(ratios)[ceil(0.95 * len(ratios)) - 1]


def paired_noise_p95(samples, discard=2, effective=8, lag=5):
    """P95 of |(gain1 + gain2) / 2| under the same-tier null hypothesis.

    Accept one consecutive Sample stream or its device times in microseconds.
    Each pair uses two disjoint A/A/A trials. The second starts lag-1 steps
    after the first ends because the observation precedes the next dispatch.
    Use cumulative device times as a relative clock for the same interpolation
    as score_aba. This statistic does not estimate wall-clock throughput.
    """
    if any(type(n) is not int for n in (discard, effective, lag)) or discard < 0 or effective < 1 or lag < 1:
        raise ValueError("invalid paired confirmation window or lag")
    rows = list(samples)
    if rows and isinstance(rows[0], Sample):
        first = rows[0]
        if any(
            not isinstance(row, Sample)
            or row.cores != first.cores
            or row.bucket != first.bucket
            or row.step_id != first.step_id + i
            for i, row in enumerate(rows)
        ):
            raise ValueError("paired noise requires consecutive same-tier samples from one bucket")
        rows = [row.device_step_us for row in rows]
    if not all(_positive(us) for us in rows):
        raise ValueError("invalid paired timing")
    arm = discard + effective
    trial = 3 * arm
    stride = 2 * trial + lag - 1

    def gain(offset):
        means, centers = [], []
        elapsed = 0
        for i in range(offset, offset + trial, arm):
            group = rows[i + discard : i + arm]
            means.append(fmean(group))
            first = elapsed + sum(rows[i : i + discard + 1])
            elapsed += sum(rows[i : i + arm])
            centers.append((first + elapsed) / 2)
        weight = (centers[1] - centers[0]) / (centers[2] - centers[0])
        ref = means[0] + weight * (means[2] - means[0])
        return (ref - means[1]) / ref

    values = [abs((gain(i) + gain(i + trial + lag - 1)) / 2) for i in range(0, len(rows) - stride + 1, stride)]
    if len(values) < 20:
        raise ValueError("need at least 20 nonoverlapping double confirmations for P95")
    return sorted(values)[ceil(0.95 * len(values)) - 1]


def replay(trace, config, calibration=None):
    """Reproduce suggestions for every launch from ordered coordinator events.

    Each dispatch event carries step_id and cores. Sample events carry the
    fields of Sample. reset(reason) marks invalidations and quality events
    are deliberately ignored. Preserve exact event order and watermark times.
    """
    if calibration is None:
        calibration = getattr(config, "calibration", None)
    policy = Controller(config, calibration)
    result = []
    names = {f.name for f in fields(Sample)}
    for row in trace:
        # The sink interleaves per-rank timing, decisions, windows and policy
        # events. Only sample/reset/dispatch may change the policy state.
        kind = row.get("event")
        if kind is None:
            if row.get("kind") == "decision":
                actual = {k: v for k, v in row.items() if k not in ("kind", "step_id")}
                if actual != policy.decision:
                    raise ValueError(f"decision mismatch at step {row['step_id']}")
            continue
        if kind == "reset":
            if row["reason"] == "current_unavailable":
                policy.retire_to_safe()
            policy.reset(row["reason"])
        elif kind == "sample":
            policy.observe(Sample(**{name: row[name] for name in names if name in row}))
        elif kind == "dispatch":
            # Runtime.resolve emits this immediately *after* dispatched().
            # proposed is for the next coordination, not the current launch.
            policy.dispatched(row["step_id"], row["cores"])
            values = dict(proposed=policy.proposal, committed=policy.committed)
            if any(key in row and row[key] != value for key, value in values.items()):
                raise ValueError(f"policy replay mismatch at step {row['step_id']}: expected {values}")
            result.append(dict(step_id=row["step_id"], cores=row["cores"], **values, decision=policy.decision))
        elif kind != "quality":
            raise ValueError(f"unknown policy event {kind!r}")
    return result


def compare(actual, reference):
    """Raise at the first divergent decision or truncated trace."""
    if len(actual) != len(reference):
        raise ValueError(f"trace length mismatch: {len(actual)} vs {len(reference)}")
    for index, (a, b) in enumerate(zip(actual, reference)):
        if a != b:
            raise ValueError(f"trace mismatch at index {index}: {a} vs {b}")
    return True


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            yield row


def _startup(paths):
    by_rank, headers = {}, {}
    for path in paths:
        head = next(_rows(path), {})
        rank = head.get("rank")
        if head.get("kind") != "startup" or type(rank) is not int or rank not in range(16) or rank in by_rank:
            raise ValueError(f"{path}: missing startup, duplicate rank or invalid rank {rank}")
        by_rank[rank], headers[rank] = path, head
    if len(by_rank) != 16:
        raise ValueError(f"need one file per rank, missing {sorted(set(range(16)) - by_rank.keys())}")
    base = headers[0]
    manifest = base["manifest"]
    validate_startup(manifest["dp"], manifest["ep"], [head["manifest"] for head in headers.values()])
    cfg = Config.parse(manifest["config"])
    ready = tuple(base["ready"])
    required = cfg.fixed_cores if cfg.mode == "fixed" else cfg.safe_cores
    if (
        cfg.mode == "off"
        or 20 not in ready
        or required not in ready
        or ready != tuple(n for n in cfg.candidates if n in ready)
    ):
        raise ValueError("invalid startup graph registry")
    # Free/allocated bytes may differ by rank. Only compare graph identity,
    # layer count and the KV capacity guaranteed by startup validation.
    registry = set()
    for head in headers.values():
        if head["bucket"] != base["bucket"] or tuple(head["ready"]) != ready:
            raise ValueError("inconsistent workload or ready graphs")
        entries = [r for r in head["ledger"] if r["cores"] in ready]
        if tuple(r["cores"] for r in entries) != ready:
            raise ValueError("missing graph ledger")
        registry.update((r["descriptor"], r["layers"], r["graph_epoch"], r["blocks"]) for r in entries)
    if len(registry) != 1:
        raise ValueError("inconsistent descriptor, coverage, graph epoch or KV capacity")
    _, layers, epoch, blocks = registry.pop()
    if layers <= 0 or blocks < cfg.min_kv_blocks:
        raise ValueError("insufficient layer coverage or KV capacity")
    return by_rank, replace(cfg, candidates=ready), base["bucket"], epoch


def _steps(path, rank, through):
    stream = _rows(path)
    next(stream)
    expected = 1
    for row in stream:
        kind = row.get("kind")
        if kind in ("startup", "ring_full"):
            raise ValueError(f"{path}: multiple runs or event loss before step {expected}")
        if kind != "step":
            continue
        if row["rank"] != rank or row["step_id"] != expected:
            raise ValueError(f"{path}: expected rank {rank} step {expected}, got {row['rank']}:{row['step_id']}")
        yield row
        if expected == through:
            return
        expected += 1


def _coordinator(path, cfg, through):
    events, samples, launches = [], {}, {}
    watermark, last_completion, last_stamp = -1, -1, -1
    for row in _rows(path):
        event = row.get("event")
        if event == "sample":
            s = row["step_id"]
            if s <= last_completion or s not in launches or row["watermark"] < max(s, watermark):
                raise ValueError(f"stale, reordered or undispatched sample {s}")
            stamp = row["completed_us"]
            if stamp is not None:
                if not _positive(stamp) or stamp <= last_stamp:
                    raise ValueError(f"nonmonotonic completion timestamp at step {s}")
                last_stamp = stamp
            samples[s] = row
            last_completion, watermark = s, row["watermark"]
        elif event == "dispatch":
            if through is not None and row["step_id"] > through:
                break
            if not {"proposed", "committed"} <= row.keys() or row["step_id"] in launches:
                raise ValueError(f"duplicate or incomplete dispatch at step {row['step_id']}")
            launches[row["step_id"]] = row
        elif row.get("kind") == "step" and row["step_id"] == through:
            break
        if event or row.get("kind") == "decision":
            events.append(row)
    replay(events, cfg)
    return samples, launches


_COMMON = (
    "group_epoch",
    "graph_epoch",
    "policy_epoch",
    "graph_id",
    "cores",
    "eligible",
    "applied",
    "pending_cores",
    "apply_at",
    "ready_mask",
    "ack_mask",
    "completed",
    "eligibility_reason",
)


def _check_timing(rows, sample, bucket):
    first = rows[0]
    step = first["step_id"]
    if any(
        not r["valid"]
        or not _positive(r["device_step_us"])
        or not _positive(r["target_graph_us"])
        or r["route_rows"] < 0
        or not r["local_eligible"]
        or r["mapping_epoch"] != first["mapping_epoch"]
        or r["config_epoch"] != r["policy_epoch"]
        or (r["requests"], r["rows"], r["padded"], r["uniform"]) != (64, 256, 256, 4)
        or (r["verified"], r["drafted"]) != (192, 192)
        or not 0 <= r["accepted"] <= r["verified"]
        for r in rows
    ):
        raise ValueError(f"invalid target workload, timing or draft counts at step {step}")
    slow = max(rows, key=lambda r: r["device_step_us"])
    if sample is not None:
        routes = [r["route_rows"] for r in rows]
        if (
            not max(routes)
            or sample["cores"] != first["cores"]
            or sample["slow_rank"] != slow["rank"]
            or sample["device_step_us"] != slow["device_step_us"]
            or sample["target_graph_us"] != max(r["target_graph_us"] for r in rows)
            or sample["bucket"] != f"{bucket}:{first['mapping_epoch']}"
            or not isclose(sample["kv_mean"], fmean(r["kv_mean"] for r in rows))
            or not isclose(sample["route_skew"], max(routes) / fmean(routes))
        ):
            raise ValueError(f"coordinator aggregation mismatch at step {step}")
    return slow


def audit(paths, min_samples=1, through_step=None):
    """Validate one EP16 launch. Keep only rank-0 events and one rank matrix in memory."""
    if min_samples < 0 or (through_step is not None and through_step < 1):
        raise ValueError("invalid sample minimum or prefix")
    paths, cfg, bucket, graph_epoch = _startup(paths)
    samples, launches = _coordinator(paths[0], cfg, through_step)
    streams = [_steps(paths[i], i, through_step) for i in range(16)]
    current = cfg.fixed_cores if cfg.mode == "fixed" else cfg.initial_cores
    target = committed = current
    descriptor = None
    policy_epoch = pending = due = steps = switches = accepted = verified = checked = 0
    expected = deque()
    hist, slow_ranks, durations = Counter(), Counter(), []
    for rows in zip_longest(*streams):
        steps += 1
        if None in rows:
            raise ValueError(f"unequal rank lengths at step {steps}")
        r = rows[0]
        if any(any(row[k] != r[k] for k in _COMMON) for row in rows[1:]):
            raise ValueError(f"rank plan mismatch at step {steps}")
        if r["group_epoch"] != cfg.group_epoch or r["graph_epoch"] != graph_epoch:
            raise ValueError(f"stale group or graph at step {steps}")
        if r["applied"]:
            if not pending or due != steps or r["cores"] != pending or r["ack_mask"] != 65535:
                raise ValueError(f"unacknowledged or late change at step {steps}")
            current, policy_epoch = pending, policy_epoch + 1
            switches += 1
        if r["policy_epoch"] != policy_epoch:
            raise ValueError(f"invalid policy epoch at step {steps}")
        if r["pending_cores"]:
            if (
                r["pending_cores"] not in cfg.candidates
                or r["apply_at"] <= steps
                or (pending and (pending, due) != (r["pending_cores"], r["apply_at"]))
                or (pending and r["ack_mask"] != 65535)
                or (not pending and (r["apply_at"] != steps + cfg.commit_lead_steps or r["pending_cores"] != target))
            ):
                raise ValueError(f"invalid proposal at step {steps}")
        elif r["apply_at"] or (pending and not r["applied"] and not r["eligibility_reason"]):
            raise ValueError(f"lost proposal at step {steps}")
        pending, due = r["pending_cores"], r["apply_at"]
        if expected and expected[0] + cfg.lag == steps:
            old = expected.popleft()
            if old not in samples:
                raise ValueError(f"missing coordinator sample for step {old}")
        if r["eligibility_reason"] not in ("", "holding"):
            expected.clear()
        if not r["eligible"]:
            if r["cores"] or r["graph_id"] != -1 or steps in launches or steps in samples:
                raise ValueError(f"native step used target variant at step {steps}")
            if r["eligibility_reason"] == "current_unavailable":
                committed = cfg.safe_cores
            target = committed
            continue
        launch = launches.get(steps)
        if descriptor is None:
            descriptor = r["graph_id"]
        if (
            r["cores"] != current
            or r["graph_id"] <= 0
            or r["graph_id"] != descriptor
            or current not in cfg.candidates
            or not r["ready_mask"] & core_mask([current])
            or not launch
            or launch["cores"] != current
            or (cfg.mode != "adaptive" and current != committed)
        ):
            raise ValueError(f"invalid dispatch at step {steps}")
        committed = launch["committed"]
        target = launch["proposed"] if cfg.mode == "adaptive" else committed
        slow = _check_timing(rows, samples.get(steps), bucket)
        expected.append(steps)
        checked += int(steps in samples)
        hist[current] += 1
        slow_ranks[slow["rank"]] += 1
        durations.append(slow["device_step_us"])
        accepted += sum(row["accepted"] for row in rows)
        verified += sum(row["verified"] for row in rows)
    if not steps or (through_step is not None and steps != through_step):
        raise ValueError("empty or truncated EP16 trace")
    if through_step is None and (len(launches) != len(durations) or len(samples) != checked):
        raise ValueError("dispatch or sample lacks corresponding rank records")
    if checked < min_samples:
        raise ValueError(f"only {checked} aligned samples, expected at least {min_samples}")
    return dict(
        mode=cfg.mode,
        ranks=16,
        steps=steps,
        native_steps=steps - len(durations),
        launches=dict(hist),
        samples=checked,
        unsampled_launches=len(durations) - checked,
        switches=switches,
        mean_max_device_us=fmean(durations) if durations else None,
        slow_ranks=dict(slow_ranks),
        accepted=accepted,
        verified=verified,
        acceptance_rate=accepted / verified if verified else None,
    )


def main():
    cli = argparse.ArgumentParser(description="Audit a single run using rank JSONL files from both EP16 nodes.")
    cli.add_argument("paths", nargs="+", type=Path, help="one or more trace directories or 16 rank files")
    cli.add_argument("--min-samples", type=int, default=1)
    cli.add_argument("--through-step", type=int, help="check only a complete prefix of the asynchronous trace")
    args = cli.parse_args()
    paths = [p for path in args.paths for p in (path.glob("rank*-g*.jsonl") if path.is_dir() else [path])]
    try:
        report = audit(paths, args.min_samples, args.through_step)
    except (OSError, ProtocolError, TypeError, KeyError, ValueError) as exc:
        cli.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
