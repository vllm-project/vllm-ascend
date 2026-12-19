# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# ruff: noqa: E402
"""PR two-card entry point for the scale_and_add Triton correctness cases.

The three basic cases are shared with the nightly single-card job via
``scale_and_add_test_utils``; this file defines the local ``def test_*`` wrapper
(the coverage HTML generator walks ``ast.FunctionDef`` nodes, so the test must
be defined here, not re-exported). Suite-specific nightly coverage (FP32,
boundary, guard rows) lives in the nightly test file.
"""

import sys
from pathlib import Path

# This file sits six directories deep under tests/e2e/pull_request/two_card/ops/
# triton, so parents[6] is the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

import pytest

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.scale_and_add_test_utils import (
    BASIC_CASES,
    REQUIRES_A2_A3,
    assert_scale_and_add_correct,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


@pytest.fixture(scope="module", autouse=True)
def init_triton_device_properties():
    init_device_properties_triton()


@REQUIRES_A2_A3
@pytest.mark.parametrize(("shape", "dtype", "scale"), BASIC_CASES)
def test_scale_and_add_triton_correctness(shape, dtype, scale):
    """compare the correctness of scale_and_add_triton with the PyTorch baseline."""
    assert_scale_and_add_correct(shape, dtype, scale)
