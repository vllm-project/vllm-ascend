# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Exercise final-norm host dispatch without an NPU; kernel math is separate."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def wrappers():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/hc.py"
    names = {
        "_hc_combine_norm_impl",
        "_hc_combine_final_norm",
        "_hc_combine_final_norm_segmented",
        "_hc_combine_norm_needs_wide_offsets",
        "_row_major_offset_exceeds_int32",
    }
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name in names]
    kernel = Mock()

    class Launch:
        def __getitem__(self, grid):
            return kernel

    scope = {
        "torch": torch,
        "tl": SimpleNamespace(constexpr=lambda v: v),
        "triton": SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda n: 1 << (n - 1).bit_length()
        ),
        "_validate_combine_final_inputs": lambda r, b, i, h: (r.shape[0], r.shape[1] // h, b.shape[0]),
        "_hc_combine_norm_kernel": Launch(),
        "_hc_combine_final_norm_segmented_kernel": Launch(),
    }
    constants = [
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.Assign) and all(isinstance(v, ast.Name) and v.id.isupper() for v in n.targets)
    ]
    exec(compile(ast.Module(body=[*constants, *nodes], type_ignores=[]), str(path), "exec"), scope)
    return scope, kernel


@pytest.mark.parametrize("name", ["_hc_combine_final_norm", "_hc_combine_final_norm_segmented"])
@pytest.mark.parametrize("rows", [0, 2, 125])
def test_final_norm_accepts_three_field_validation_contract(wrappers, name, rows):
    scope, kernel = wrappers
    residual = torch.empty(rows, 32)
    combined, normalized = scope[name](residual, torch.empty(rows, 8), None, torch.ones(8), 1e-6, 4)
    assert combined.shape == normalized.shape == residual.shape
    assert kernel.call_count == int(rows > 0)


@pytest.mark.parametrize("name", ["_hc_combine_final_norm", "_hc_combine_final_norm_segmented"])
def test_final_norm_rejects_partial_output_before_kernel_launch(wrappers, name):
    scope, kernel = wrappers
    with pytest.raises(ValueError, match="one block-output row per residual row"):
        scope[name](torch.empty(4, 32), torch.empty(2, 8), None, torch.ones(8), 1e-6, 4)
    kernel.assert_not_called()
