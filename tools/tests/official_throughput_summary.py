# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publish each validated official benchmark result to an atomic run summary."""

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
    # Re-publishing the same point replaces its row, without inflating progress.
    key = (case, concurrency, repeat)
    for index, existing in enumerate(summary["runs"]):
        if (existing["case"], existing["concurrency"], existing["repeat"]) == key:
            summary["runs"][index] = row
            break
    else:
        summary["runs"].append(row)
    completed = len(summary["runs"])
    if completed > summary["expected_points"]:
        raise ValueError("More completed points than expected")
    summary.update(
        completed_points=completed,
        complete=completed == summary["expected_points"],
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
    update = commands.add_parser("update", help="Validate and immediately publish one completed point")
    update.add_argument("run_dir", type=Path)
    update.add_argument("--case", required=True)
    for field in ("concurrency", "repeat", "seed", "num-prompts", "input-tokens", "output-tokens", "prefix-tokens"):
        update.add_argument(f"--{field}", type=int, required=True)
    arguments = vars(parser.parse_args(argv))
    command = arguments.pop("command")
    try:
        summary = initialize_summary(**arguments) if command == "init" else update_summary(**arguments)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Summary failed: {error}\n")
    print(
        f"Summary: {arguments['run_dir'] / 'summary.json'} "
        f"({summary['completed_points']}/{summary['expected_points']} points)"
    )


if __name__ == "__main__":
    main()
