# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Compare A0 (main OFF), A1 (main ON), B0 (branch OFF), B1 (branch ON).

Example:
    python summarize_av_tp_validation.py A0.json A1.json B0.json B1.json \
        --output comparison.json

Reads benchmark JSON only; no vLLM installation or accelerator is required.
Acceptance rate uses proposed drafts, including drafts AV may discard.
Verified/proposed retention is available only when the actual verified counter
was recorded; older benchmark JSON without this counter reports null/n/a.
Output hashes cover only the first timed iteration of each batch size.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any

ROLES = ("A0", "A1", "B0", "B1")
EXPECTED_AV = ("off", "on", "off", "on")


def normalized_config(run: dict[str, Any]) -> dict[str, Any]:
    engine = copy.deepcopy(run["engine"])
    if engine["speculative_config"]["enable_adaptive_verification"] != (run["av"] == "on"):
        raise ValueError("AV metadata disagrees with engine configuration")
    engine["speculative_config"]["enable_adaptive_verification"] = False
    return {"engine": engine, **{key: run[key] for key in ("input_len", "output_len", "warmup", "iterations")}}


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize_row(run: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    times = row["latencies_s"]
    if len(times) != run["iterations"] or not times:
        raise ValueError("Timed iteration count does not match the recorded configuration")
    if not all(math.isfinite(value) and value > 0 for value in times):
        raise ValueError("Latencies must be finite and positive")
    expected_tokens = row["batch_size"] * run["output_len"] * len(times)
    if row["actual_output_tokens"] != expected_tokens:
        raise ValueError(f"Actual output tokens {row['actual_output_tokens']} != expected {expected_tokens}")
    halfway = len(times) // 2
    drift = statistics.median(times[halfway:]) / statistics.median(times[:halfway]) - 1 if halfway else None
    counts = row.get("spec_counter_deltas", {})
    proposed = counts.get("vllm:spec_decode_num_draft_tokens")
    verified = counts.get("vllm:spec_decode_num_verified_tokens")
    accepted = counts.get("vllm:spec_decode_num_accepted_tokens")
    proposed_rate = row.get("proposed_draft_acceptance_rate", row.get("draft_acceptance_rate"))
    if accepted is not None and proposed:
        proposed_rate = accepted / proposed
    return {
        "label": run["label"],
        "iterations": len(times),
        "actual_output_tokens": expected_tokens,
        "output_tokens_per_s": expected_tokens / sum(times),
        "p50_latency_s": percentile(times, 0.5),
        "p90_latency_s": percentile(times, 0.9),
        "latency_cv": statistics.stdev(times) / statistics.mean(times) if len(times) > 1 else None,
        "second_half_latency_drift": drift,
        "mean_acceptance_length": row.get("mean_acceptance_length"),
        "proposed_draft_acceptance_rate": proposed_rate,
        "proposed_draft_tokens": proposed,
        "actual_verified_draft_tokens": verified,
        "actual_verified_to_proposed_retention": verified / proposed if verified is not None and proposed else None,
        "spec_counter_deltas": counts,
    }


def compare(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if [run["av"] for run in runs] != list(EXPECTED_AV):
        raise ValueError("Inputs must be ordered A0(main OFF), A1(main ON), B0(branch OFF), B1(branch ON)")
    config = normalized_config(runs[0])
    if any(normalized_config(run) != config for run in runs[1:]):
        raise ValueError("Engine/workload configuration differs beyond the AV switch")
    batches = [{row["batch_size"]: row for row in run["results"]} for run in runs]
    if any(len(rows) != len(run["results"]) for rows, run in zip(batches, runs)):
        raise ValueError("Duplicate batch size in a report")
    if not batches[0] or any(set(rows) != set(batches[0]) for rows in batches[1:]):
        raise ValueError("Batch-size sets are empty or differ between reports")
    results = []
    for batch_size in sorted(batches[0]):
        rows = [batch[batch_size] for batch in batches]
        if len({row["prompt_token_sha256"] for row in rows}) != 1:
            raise ValueError(f"B={batch_size}: prompt hashes differ")
        hashes = [row["first_iteration_output_sha256"] for row in rows]
        if any(len(value) != batch_size for value in hashes):
            raise ValueError(f"B={batch_size}: first-iteration output hash count is invalid")
        summaries = {role: summarize_row(run, row) for role, run, row in zip(ROLES, runs, rows)}
        a0, a1, b0, b1 = (summaries[role]["p50_latency_s"] for role in ROLES)
        results.append(
            {
                "batch_size": batch_size,
                "first_iteration_outputs_equal": all(value == hashes[0] for value in hashes[1:]),
                "runs": summaries,
                "main_av_speedup": a0 / a1,
                "branch_av_speedup": b0 / b1,
                "branch_vs_main_off_speedup": a0 / b0,
                "branch_vs_main_on_speedup": a1 / b1,
                "relative_av_gain": (b0 / b1) / (a0 / a1),
            }
        )
    return {"normalized_config": config, "results": results}


def optional_number(value: float | None, percentage: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.2%}" if percentage else f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for role in ROLES:
        parser.add_argument(role, type=Path)
    parser.add_argument("--output", type=Path, help="Optional comparison JSON destination")
    args = parser.parse_args()
    try:
        runs = [json.loads(getattr(args, role).read_text(encoding="utf-8")) for role in ROLES]
        report = compare(runs)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    report["sources"] = {role: str(getattr(args, role)) for role in ROLES}
    print("All speedups use p50 batch latency; >1 means faster. Timing includes prefill.")
    for result in report["results"]:
        print(f"\nB={result['batch_size']} first_iteration_outputs_equal={result['first_iteration_outputs_equal']}")
        print(
            "Run  output_tok/s  p50_s    p90_s    latency_CV  half_drift  meanAL  proposed_acceptance  actual_retention"
        )
        for role, row in result["runs"].items():
            print(
                f"{role:3}  {row['output_tokens_per_s']:12.2f}  {row['p50_latency_s']:7.4f}  "
                f"{row['p90_latency_s']:7.4f}  {optional_number(row['latency_cv'], True):>10}  "
                f"{optional_number(row['second_half_latency_drift'], True):>10}  "
                f"{optional_number(row['mean_acceptance_length']):>6}  "
                f"{optional_number(row['proposed_draft_acceptance_rate']):>19}  "
                f"{optional_number(row['actual_verified_to_proposed_retention']):>16}"
            )
            print(
                "     actual verified/proposed tokens: "
                f"{row['actual_verified_draft_tokens']}/{row['proposed_draft_tokens']}"
            )
        for key in (
            "main_av_speedup",
            "branch_av_speedup",
            "branch_vs_main_off_speedup",
            "branch_vs_main_on_speedup",
            "relative_av_gain",
        ):
            print(f"{key}: {result[key]:.4f}x")
        if not result["first_iteration_outputs_equal"]:
            print("WARNING: First-iteration outputs differ; investigate correctness separately.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
