# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish benchmark results and failure locations to an atomic run summary."""

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from tools.tests.vq2a8_benchmark_common import validate_result, write_json


def initialize_summary(run_dir, *, model_path, model_name, mode, group, expected_points):
    if expected_points < 1:
        raise ValueError("expected_points must be positive")
    path = Path(run_dir) / "summary.json"
    if path.exists():
        raise FileExistsError(f"Summary already exists: {path}; use a new run directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": 1,
        "model_path": model_path,
        "model_name": model_name,
        "mode": mode,
        "group": group,
        "expected_points": expected_points,
        "completed_points": 0,
        "failed_points": 0,
        "status": "running",
        "complete": False,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "runs": [],
    }
    write_json(path, summary)
    return summary


def update_summary(
    run_dir, *, case, concurrency, repeat, seed, num_prompts, input_tokens, output_tokens, prefix_tokens
):
    """Keep earlier points intact if validation or publication of this point fails."""
    if min(concurrency, repeat, num_prompts, input_tokens, output_tokens) < 1:
        raise ValueError("Concurrency, repeat, request count and token lengths must be positive")
    if seed < 0 or not 0 <= prefix_tokens <= input_tokens:
        raise ValueError("Invalid seed or prefix length")
    run_dir = Path(run_dir).resolve()
    path = run_dir / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    result_path = (run_dir / f"{case}_c{concurrency}_r{repeat}" / "result.json").resolve()
    relative_path = result_path.relative_to(run_dir)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    metrics = validate_result(result, SimpleNamespace(num_prompts=num_prompts, output_len=output_tokens), concurrency)
    if any(length != input_tokens for length in result["input_lens"]):
        raise ValueError("Input token mismatch")
    if result.get("total_input_tokens") != num_prompts * input_tokens:
        raise ValueError("Total input token mismatch")
    for metric in ("ttft", "tpot", "itl", "e2el"):
        for statistic in ("mean", "median", "std", "p50", "p90", "p95", "p99"):
            key = f"{statistic}_{metric}_ms"
            if key in result:
                value = result[key]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid latency metric: {key}")
                metrics[key] = value
    row = {
        "status": "passed",
        "case": case,
        "concurrency": concurrency,
        "repeat": repeat,
        "seed": seed,
        "num_prompts": num_prompts,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "prefix_tokens": prefix_tokens,
        "total_input_tokens": result["total_input_tokens"],
        "result_file": str(relative_path),
        **metrics,
    }
    return _publish_row(path, summary, row)


def record_failure(run_dir, *, stage, exit_code, log_dir, serve_log, **point):
    """Record a failed point, or a setup failure before any point was attempted."""
    path = Path(run_dir) / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    failure = {
        "stage": stage,
        "exit_code": exit_code,
        "log_dir": str(log_dir),
        "serve_log": str(serve_log),
    }
    if point:
        return _publish_row(path, summary, {**point, "status": "failed", "failure": failure})
    summary.update(status="failed", complete=False, failure=failure, updated_at=datetime.now(timezone.utc).isoformat())
    write_json(path, summary)
    return summary


def _publish_row(path, summary, row):
    # Re-publishing the same point replaces its row, without inflating progress.
    key = (row["case"], row["concurrency"], row["repeat"])
    for index, existing in enumerate(summary["runs"]):
        if (existing["case"], existing["concurrency"], existing["repeat"]) == key:
            summary["runs"][index] = row
            break
    else:
        summary["runs"].append(row)
    if len(summary["runs"]) > summary["expected_points"]:
        raise ValueError("More attempted points than expected")
    completed = sum(item.get("status", "passed") == "passed" for item in summary["runs"])
    failed = len(summary["runs"]) - completed
    complete = completed == summary["expected_points"]
    summary.pop("failure", None)
    summary.update(
        completed_points=completed,
        failed_points=failed,
        complete=complete,
        status="failed" if failed else "complete" if complete else "running",
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    write_json(path, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    initialize = commands.add_parser("init", help="Create an empty summary before running benchmarks")
    initialize.add_argument("run_dir", type=Path)
    for field in ("model-path", "model-name", "mode", "group"):
        initialize.add_argument(f"--{field}", required=True)
    initialize.add_argument("--expected-points", type=int, required=True)
    for name in ("update", "fail", "abort"):
        command_parser = commands.add_parser(name)
        command_parser.add_argument("run_dir", type=Path)
        if name != "abort":
            command_parser.add_argument("--case", required=True)
            for field in (
                "concurrency",
                "repeat",
                "seed",
                "num-prompts",
                "input-tokens",
                "output-tokens",
                "prefix-tokens",
            ):
                command_parser.add_argument(f"--{field}", type=int, required=True)
        if name != "update":
            for field in ("stage", "log-dir", "serve-log"):
                command_parser.add_argument(f"--{field}", required=True)
            command_parser.add_argument("--exit-code", type=int, required=True)
    arguments = vars(parser.parse_args(argv))
    command = arguments.pop("command")
    try:
        if command == "init":
            summary = initialize_summary(**arguments)
        elif command == "update":
            summary = update_summary(**arguments)
        else:
            summary = record_failure(**arguments)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Summary failed: {error}\n")
    print(
        f"Summary: {arguments['run_dir'] / 'summary.json'} "
        f"({summary['completed_points']}/{summary['expected_points']} points)"
    )


if __name__ == "__main__":
    main()
