# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
# ruff: noqa: E402
"""PR two-card entry point for the scale_and_add Triton correctness cases.

The three basic cases are shared with the nightly single-card job via
``scale_and_add_test_utils``; this file only re-exports them so they run under
the PR (two-card) CI lane. Suite-specific nightly coverage (FP32, boundary,
guard rows) lives in the nightly test file.
"""

import sys
from pathlib import Path

# The shared utils live under the nightly triton directory; add the repo root
# so the absolute import resolves regardless of the pytest rootdir.
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.scale_and_add_test_utils import (  # noqa: E402
    init_triton_device_properties,  # noqa: F401  (autouse fixture, must be imported to register)
    test_scale_and_add_triton_correctness,
)

__all__ = ["test_scale_and_add_triton_correctness"]
