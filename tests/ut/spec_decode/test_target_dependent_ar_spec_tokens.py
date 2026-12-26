# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Regression tests for clamped speculative step counts (issue #25958).

The scheduler clamps the per-step draft count to the headroom left before
``max_model_len`` on its own rank. Two things must then hold in the
target-dependent AR speculator: every DP rank drafts the same number of
steps (the minimum local count), and a count clamped below the captured
step count must not replay the merged FULL draft graph.
"""

import ast
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

SPECULATOR_PATH = (
    Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/target_dependent_ar/speculator.py"
)


class _CgMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


def _load_helpers() -> dict[str, Any]:
    """Execute the production helpers without importing the NPU runtime."""
    tree = ast.parse(SPECULATOR_PATH.read_text(encoding="utf-8"))
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"agree_num_speculative_tokens_across_dp", "full_graph_would_overrun_spec_tokens"}
    ]
    assert len(helpers) == 2
    namespace: dict[str, Any] = {"Any": Any, "torch": torch, "CUDAGraphMode": _CgMode}
    module = ast.Module(body=helpers, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(SPECULATOR_PATH), "exec"), namespace)
    return namespace


def _sum_all_reduce(per_rank_counts: list[int], dp_rank: int):
    """Fake ``cpu_all_reduce_`` SUM semantics for a fixed DP group.

    Each rank contributes a tensor with only its own slot set; the sum
    leaves every rank's count in its slot on every rank.
    """

    def all_reduce(counts: torch.Tensor) -> torch.Tensor:
        expected_local = torch.zeros(len(per_rank_counts), dtype=counts.dtype)
        expected_local[dp_rank] = per_rank_counts[dp_rank]
        assert counts.tolist() == expected_local.tolist()
        counts.copy_(torch.tensor(per_rank_counts, dtype=counts.dtype))
        return counts

    return all_reduce


@pytest.mark.parametrize(
    ("per_rank_counts", "expected"),
    [
        ([3, 3], 3),
        # One rank at the max_model_len boundary clamps to 0; the other
        # rank must not enter the multi-step draft decode alone.
        ([0, 3], 0),
        ([3, 0], 0),
        # Partial headroom on one rank bounds every rank.
        ([2, 3], 2),
        ([3, 1, 2], 1),
    ],
)
def test_agree_num_speculative_tokens_across_dp_takes_min(per_rank_counts, expected):
    agree = _load_helpers()["agree_num_speculative_tokens_across_dp"]
    for dp_rank, local_count in enumerate(per_rank_counts):
        assert agree(local_count, len(per_rank_counts), dp_rank, _sum_all_reduce(per_rank_counts, dp_rank)) == expected


@pytest.mark.parametrize(
    ("cg_mode", "num_speculative_steps", "expected"),
    [
        # Clamped 3 -> 2 near max_model_len: replaying the merged FULL
        # graph would still draft the third token past the limit.
        (_CgMode.FULL, 2, True),
        (_CgMode.FULL, 0, True),
        (_CgMode.FULL, 3, False),
        (_CgMode.FULL, None, False),
        (_CgMode.PIECEWISE, 2, False),
        (_CgMode.NONE, 2, False),
    ],
)
def test_full_graph_would_overrun_spec_tokens(cg_mode, num_speculative_steps, expected):
    would_overrun = _load_helpers()["full_graph_would_overrun_spec_tokens"]
    assert would_overrun(cg_mode, num_speculative_steps, captured_num_speculative_steps=3) is expected


def test_clamp_spec_tokens_partial_and_zero():
    from vllm_ascend.core.scheduler_output import clamp_spec_tokens_to_schedule

    # Partial K: two tokens of headroom after the sampled token.
    req = SimpleNamespace(request_id="req-1", num_computed_tokens=131068)
    assert clamp_spec_tokens_to_schedule(3, 131072, [req], {"req-1": 1}, 1) == 2
    # An already-zero count (dynamic SD) stays zero without scanning reqs.
    assert clamp_spec_tokens_to_schedule(0, 131072, [req], {"req-1": 1}, 1) == 0
    # No scheduled requests (idle DP rank) leaves the count untouched, so
    # the rank still participates in the draft collectives.
    assert clamp_spec_tokens_to_schedule(3, 131072, [], {}, 1) == 3
