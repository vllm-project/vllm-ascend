# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure matched HTTP completion frontiers across fixed and dynamic EPLB runs."""

import argparse
import hashlib
import json
import math
import time
from bisect import bisect_left, bisect_right
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen


def replay(args):
    if args.tokens < 1:
        raise ValueError("--tokens must be positive")
    prompts = json.loads(args.prompts.read_text())
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p for p in prompts):
        raise ValueError("expected a nonempty JSON array of prompt strings")
    payload = dict(
        model=args.model,
        prompt=prompts,
        temperature=0,
        max_tokens=args.tokens,
        ignore_eos=True,
        return_token_ids=True,
        stream=True,
    )
    if args.force_token is not None:
        payload["allowed_token_ids"] = [args.force_token]
    body = json.dumps(payload).encode()
    request = Request(args.url, data=body, headers={"Content-Type": "application/json"})
    arrivals = [[] for _ in prompts]
    token_ids = [[] for _ in prompts]
    finished = set()
    start = time.perf_counter()
    utc_start = time.time()
    with urlopen(request, timeout=args.timeout) as response:
        for raw in response:
            elapsed = time.perf_counter() - start
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                break
            for choice in json.loads(data)["choices"]:
                index = choice["index"]
                ids = choice.get("token_ids") or []
                arrivals[index].extend([elapsed] * len(ids))
                token_ids[index].extend(ids)
                if choice.get("finish_reason") == "length":
                    finished.add(index)
        else:
            raise RuntimeError("incomplete streaming response")
    if len(finished) != len(prompts) or any(len(row) != args.tokens for row in arrivals):
        raise RuntimeError("incomplete token stream; verify return_token_ids and ignore_eos")
    return {
        "workload_sha256": hashlib.sha256(body).hexdigest(),
        "utc_start": utc_start,
        "token_ids": token_ids,
        "arrivals_s": arrivals,
    }


def timestamped_eplb_records(path):
    saw_timestamp = False
    with path.open(errors="replace") as log:
        for line in log:
            timestamp, _, message = line.partition(" ")
            if not timestamp.endswith("Z") or "T" not in timestamp:
                if "Ascend async EPLB cycle committed" in line:
                    raise ValueError("expected UTC log timestamps; use docker logs --timestamps")
                continue
            saw_timestamp = True
            if "EPLB load window:" in message or "Ascend async EPLB cycle committed" in message:
                yield datetime.fromisoformat(timestamp[:-1][:26] + "+00:00").timestamp(), message
    if not saw_timestamp:
        raise ValueError("empty or untimestamped server log")


def migrations(path, start, duration):
    end = start + duration
    events = []
    windows = []
    for stamp, message in timestamped_eplb_records(path):
        if stamp < start:
            continue
        if "EPLB load window:" in message:
            windows.append(stamp - start)
            continue
        if stamp <= end:
            _, found, value = message.partition(" rank_transfers=")
            if not found:
                raise ValueError("cycle log has no transfer count; use a STAIR run with explicit sources")
            # Subtracting a Unix timestamp can round an in-range commit past the last token.
            elapsed = min(stamp - start, duration)
            events.append({"elapsed_s": elapsed, "rank_transfers": int(value.split()[0])})
    return events, windows


def cycle_deltas(cycles, windows, frontier, lead):
    """Rebase each unambiguous, fully observed cycle to the last pre-window token."""
    previous = float("-inf")
    for cycle in cycles:
        commit = cycle["elapsed_s"]
        observed = [t for t in windows if previous < t <= commit]
        previous = commit
        if len(observed) != 1 or observed[0] < 0 or not cycle["rank_transfers"]:
            continue
        window = observed[0]
        # Exclude the first frontier reached after the next snapshot begins.
        cutoff = next((t for t in windows if t > commit), float("inf"))
        end = bisect_left(frontier, cutoff)
        after = bisect_left(frontier, commit)
        before = bisect_right(frontier, window)
        if after >= end or before == 0:
            continue
        origin = lead[before - 1]
        deficits = [i for i in range(before, end) if lead[i] <= origin]
        recovery = None
        if deficits and after <= deficits[-1] + 1 < end:
            recovery = deficits[-1] + 2
        cycle["matched_window"] = {
            "window_to_commit_s": commit - window,
            "baseline_token": before,
            "commit_token": after + 1,
            "last_token": end,
            "gain_at_commit_s": lead[after] - origin,
            "gain_at_end_s": lead[end - 1] - origin,
            "sustained_recovery_token": recovery,
        }


def serving_metrics(rows):
    # Nearest-rank percentiles over choices in this single wave.
    ttft = sorted(row[0] for row in rows)
    tpot = sorted((row[-1] - row[0]) / (len(row) - 1) for row in rows if len(row) > 1)
    metrics = {"output_tokens_per_s": sum(map(len, rows)) / max(row[-1] for row in rows)}
    for name, values in (("ttft", ttft), ("tpot", tpot)):
        for p in (95, 99):
            metrics[f"p{p}_{name}_ms"] = 1000 * values[math.ceil(len(values) * p / 100) - 1] if values else None
    return metrics


def compare(fixed, dynamic, log):
    if fixed["workload_sha256"] != dynamic["workload_sha256"]:
        raise ValueError("request payloads differ")
    rows = dynamic["arrivals_s"]
    if [len(row) for row in rows] != [len(row) for row in fixed["arrivals_s"]]:
        raise ValueError("token counts differ")
    fixed_frontier = list(map(max, zip(*fixed["arrivals_s"], strict=True)))
    dynamic_frontier = list(map(max, zip(*rows, strict=True)))
    # Positive lead means dynamic delivered token k to every choice earlier.
    lead = [a - b for a, b in zip(fixed_frontier, dynamic_frontier, strict=True)]
    start = dynamic["utc_start"]
    cycles, windows = migrations(log, start, dynamic_frontier[-1])
    moved = [event for event in cycles if event["rank_transfers"] > 0]
    same_tokens = fixed["token_ids"] == dynamic["token_ids"]
    if same_tokens:
        cycle_deltas(cycles, windows, dynamic_frontier, lead)
    crossover = None
    first_commit_token = None
    if moved:
        first_commit_token = next(
            (k for k, elapsed in enumerate(dynamic_frontier, start=1) if elapsed >= moved[0]["elapsed_s"]),
            len(dynamic_frontier),
        )
    if not same_tokens:
        outcome = "different_token_paths"
    elif not moved:
        outcome = "no_observed_transfer_commit"
    elif lead[-1] <= 0:
        outcome = "no_sustained_lead_by_horizon"
    else:
        behind = [k for k, value in enumerate(lead, start=1) if value <= 0]
        if behind and behind[-1] + 1 >= first_commit_token:
            crossover = behind[-1] + 1
            outcome = "observed_sustained_crossover"
        else:
            outcome = "already_ahead_at_commit"
    return {
        "same_output_ids": same_tokens,
        "outcome": outcome,
        "cycles": cycles,
        "fixed_metrics": serving_metrics(fixed["arrivals_s"]),
        "dynamic_metrics": serving_metrics(rows),
        "final_fixed_s": fixed_frontier[-1],
        "final_dynamic_s": dynamic_frontier[-1],
        "lead_s_by_output_token": lead,
        "first_positive_commit_by_token": first_commit_token,
        "sustained_lead_by_token_after_commit": crossover,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay")
    run.add_argument("--url", required=True, help="OpenAI-compatible /v1/completions endpoint")
    run.add_argument("--model", required=True)
    run.add_argument("--prompts", type=Path, required=True)
    run.add_argument("--tokens", type=int, required=True)
    run.add_argument("--force-token", type=int, help="constrain every output to this token for matched decode work")
    run.add_argument("--timeout", type=int, default=300)
    report = commands.add_parser("compare")
    report.add_argument("--fixed", type=Path, required=True)
    report.add_argument("--dynamic", type=Path, required=True)
    report.add_argument("--timestamped-server-log", type=Path, required=True)
    for cmd in (run, report):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay":
        result = replay(args)
    else:
        result = compare(
            json.loads(args.fixed.read_text()), json.loads(args.dynamic.read_text()), args.timestamped_server_log
        )
    args.output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
