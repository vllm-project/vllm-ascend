# SPDX-License-Identifier: Apache-2.0
"""Check the production DP shard contract without importing the NPU runtime."""

import ast
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture(scope="module")
def validate_layout():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/fused_moe/shared_experts.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "validate_shared_gate_add_shard_layout"
    )
    scope: dict[str, Any] = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope[function.name]


@pytest.mark.parametrize("rows", [0, 1, 3, 5, 31, 32, 33, 127, 129])
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_valid_split_restores_only_original_rows(validate_layout, rows, tp):
    padding = (-rows) % tp
    shard_rows = (rows + padding) // tp
    for routed_rows in {rows, rows + padding}:
        restored: list[int | None] = []
        for rank in range(tp):
            validate_layout(rows, padding, tp, rank, shard_rows, routed_rows)
            # Simulate the kernel's tail mask and the final gather/unpad.
            restored.extend(
                index if index < routed_rows else None for index in range(rank * shard_rows, (rank + 1) * shard_rows)
            )
        assert restored[:rows] == list(range(rows))


@pytest.mark.parametrize(
    "metadata",
    [
        (5, 1, 2, 0, 2, 5),  # Wrong local stride: would shift rank 1's rows.
        (5, 0, 2, 1, 3, 5),  # Padding disagrees with the actual split.
        (5, 1, 2, 1, 3, 7),  # Dispatcher/global token count mismatch.
        (5, 1, 2, 1, 3, 4),
        (5, 1, 2, 2, 3, 5),
        (5, 1, 0, 0, 3, 5),
        (-1, 1, 2, 0, 0, 0),
    ],
)
def test_rejects_incompatible_split(validate_layout, metadata):
    with pytest.raises(ValueError):
        validate_layout(*metadata)
