# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import runpy
from pathlib import Path

import pytest
import torch

# Exercise the tensor reference on CPU without loading the NPU runtime.
_SOURCE = (
    Path(__file__).resolve().parents[3] / "vllm_ascend/worker/v2/spec_decode/target_dependent_ar/draft_early_exit.py"
)
should_continue_drafting = runpy.run_path(str(_SOURCE))["should_continue_drafting"]


@pytest.mark.parametrize(
    "step, threshold, budget, expected",
    [
        (1, 0.5, 2, True),  # 1**2 - 0.5, exactly the threshold
        (1, 0.51, 2, False),
        (1, 0.01, 1, False),
        (1, 1.25, 3, True),  # spare budget, gain = 1 + 0.25
        (1, 1.26, 20, False),
        (1, 0.0, 0, False),
        (2, 0.25, 4, True),  # 1 * 0.5**2, with zero survival at the edge
        (2, 0.26, 4, False),
        (3, 0.0, 6, False),
    ],
)
def test_batch_stop(step, threshold, budget, expected):
    nan = float("nan")
    confidences = torch.tensor([[1.0, 0.5, nan], [nan, nan, nan], [0.5, 0.0, nan]])
    keep = should_continue_drafting(
        confidences, torch.tensor([7, -1, 2]), torch.tensor(step, dtype=torch.int32), torch.tensor([threshold, budget])
    )
    assert keep.ndim == 0
    assert keep.item() is expected


def test_nan_in_real_draft_keeps_running():
    keep = should_continue_drafting(
        torch.tensor([[float("nan"), 0.0]]), torch.tensor([0]), torch.tensor(1), torch.tensor([1.0, 1.0])
    )
    assert keep.item()
