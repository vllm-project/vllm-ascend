# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import datetime, timezone

import pytest

import benchmarks.benchmark_eplb_payback as benchmark
from benchmarks.benchmark_eplb_payback import compare, cycle_deltas

START = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()


def trace(arrivals):
    return {"utc_start": START, "workload_sha256": "workload", "arrivals_s": [arrivals], "token_ids": [[1] * 4]}


@pytest.mark.parametrize(
    ("arrivals", "transfers", "outcome", "crossing"),
    [
        ([1.2, 1.9, 3.1, 3.9], 2, "observed_sustained_crossover", 4),
        ([0.7, 1.7, 2.7, 3.7], 2, "already_ahead_at_commit", None),
        ([1.1, 1.9, 2.9, 4.1], 2, "no_sustained_lead_by_horizon", None),
        ([1.1, 1.9, 2.9, 3.9], 0, "no_observed_transfer_commit", None),
    ],
)
def test_paired_frontiers(tmp_path, arrivals, transfers, outcome, crossing):
    log = tmp_path / "server.log"
    log.write_text(
        f"2026-01-01T00:00:01.600000000Z Ascend async EPLB cycle committed: model=model rank_transfers={transfers}\n"
        "2026-01-01T00:00:08Z Ascend async EPLB cycle committed: model=model rank_transfers=99\n"
    )
    result = compare(trace([1.0, 2.0, 3.0, 4.0]), trace(arrivals), log)
    assert result["outcome"] == outcome
    assert result["sustained_lead_by_token_after_commit"] == crossing
    assert len(result["cycles"]) == 1


def test_mismatched_output_and_payload(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("2026-01-01T00:00:01Z Ascend async EPLB cycle committed: model=test rank_transfers=1\n")
    fixed = trace([1.0, 2.0, 3.0, 4.0])
    dynamic = trace([1.1, 2.2, 2.9, 3.9])
    dynamic["token_ids"][0][-1] = 2
    assert compare(fixed, dynamic, log)["outcome"] == "different_token_paths"
    dynamic["workload_sha256"] = "different"
    with pytest.raises(ValueError, match="payloads differ"):
        compare(fixed, dynamic, log)


def test_previous_wave_window_does_not_hide_first_cycle(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "2025-12-31T23:59:59Z EPLB load window: 32 slots collected\n"
        "2026-01-01T00:00:01.300000Z EPLB load window: 32 slots collected\n"
        "2026-01-01T00:00:02.500000Z Ascend async EPLB cycle committed: model=test rank_transfers=1\n"
    )
    measured = trace([1.0, 2.0, 3.0, 4.0])
    cycle = compare(measured, measured, log)["cycles"][0]
    assert cycle["matched_window"]["baseline_token"] == 1
    assert cycle["matched_window"]["commit_token"] == 3


def test_commit_at_last_token_stays_within_the_measured_wave(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "2026-01-01T00:00:00.200000Z Ascend async EPLB cycle committed: model=test rank_transfers=1\n"
        "2026-01-01T00:00:00.200001Z Ascend async EPLB cycle committed: model=test rank_transfers=2\n"
    )
    measured = trace([0.05, 0.1, 0.15, 0.2])
    result = compare(measured, measured, log)
    assert result["first_positive_commit_by_token"] == 4
    assert result["cycles"] == [{"elapsed_s": 0.2, "rank_transfers": 1}]


def test_commit_without_matching_frontier_token_uses_horizon(monkeypatch, tmp_path):
    log = tmp_path / "server.log"
    log.write_text("")
    monkeypatch.setattr(
        benchmark,
        "migrations",
        lambda path, start, duration: ([{"elapsed_s": 5.0, "rank_transfers": 1}], []),
    )
    measured = trace([1.0, 2.0, 3.0, 4.0])
    result = compare(measured, measured, log)
    assert result["first_positive_commit_by_token"] == len(measured["arrivals_s"][0])


def test_cycle_excludes_existing_deficit_and_next_planning_window():
    cycles = [{"elapsed_s": 3.2, "rank_transfers": 2}]
    cycle_deltas(cycles, [1.3, 4.9], [1, 2.2, 3.5, 4.7, 5.0], [-0.5, -0.7, -0.5, -0.2, -1.0])
    window = cycles[0]["matched_window"]
    assert window["baseline_token"] == 1
    assert window["commit_token"] == 3
    assert window["last_token"] == window["sustained_recovery_token"] == 4
    assert window["gain_at_end_s"] == pytest.approx(0.3)
