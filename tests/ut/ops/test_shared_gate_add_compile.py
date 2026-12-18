# SPDX-License-Identifier: Apache-2.0
"""Check direct-launch metadata and empty-input behavior without an NPU kernel."""

import ast
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode


@pytest.fixture(scope="module")
def gate_add():
    from types import SimpleNamespace
    from typing import Any

    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/qwen4_exp/moe_gate_add.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"shared_expert_gate_add", "_validate_inputs"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    launches: list[tuple[Any, tuple[Any, ...]]] = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append((grid, args))

            return launch

    scope: dict[str, Any] = {
        "torch": torch,
        "triton": SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b, next_power_of_2=lambda x: 1 << (x - 1).bit_length()
        ),
        "_shared_expert_gate_add_kernel": Kernel(),
        "_GATE_ADD_ROWS_PER_TILE": 8,
        "_GATE_ADD_FEATURES_PER_TILE": 512,
    }
    exec(compile(ast.Module(body=list[ast.stmt](nodes), type_ignores=[]), str(path), "exec"), scope)
    function = scope["shared_expert_gate_add"]
    function.launches = launches
    return function


@pytest.mark.parametrize(
    "rows,width,offset,dtype",
    [(0, 129, None, torch.float32), (1, 2560, 1, torch.bfloat16), (17, 129, 3, torch.float16)],
)
def test_fake_preserves_output_contract(gate_add, rows, width, offset, dtype):
    with FakeTensorMode():
        shared = torch.empty((rows, width + 16), dtype=dtype)[:, :width]
        gate = torch.empty((rows, 3), dtype=dtype)[:, 1:2]
        routed = torch.empty((rows + (offset or 0), width), dtype=dtype)
        result = gate_add(shared, gate, routed, offset)
        assert result.shape == shared.shape
        assert result.dtype == dtype and result.device == shared.device
        assert result.is_contiguous()
        assert result is not shared and result is not routed


@pytest.mark.parametrize("rows,width", [(0, 129), (3, 0), (1, 127), (17, 513)])
def test_strided_launch_and_empty_input_contract(gate_add, rows, width):
    gate_add.launches.clear()
    shared = torch.empty((rows, width * 2))[:, ::2]
    routed = torch.empty((rows + 2, width * 3))[:, ::3]
    gate = torch.empty((rows * 2,))[::2]
    result = gate_add(shared, gate, routed, 2)
    assert result.shape == shared.shape
    if rows == 0 or width == 0:
        assert not gate_add.launches
    else:
        assert len(gate_add.launches) == 1
        args = gate_add.launches[0][1]
        assert args[9:11] == (shared.stride(1), routed.stride(1))


def test_shard_rejects_negative_offset(gate_add):
    with FakeTensorMode():
        shared = torch.empty((1, 129))
        with pytest.raises(ValueError, match="nonnegative"):
            gate_add(shared, torch.empty((1, 1)), shared, -1)


def test_local_call_rejects_mismatched_rows(gate_add):
    with FakeTensorMode():
        shared = torch.empty((1, 129))
        with pytest.raises(ValueError, match="matching"):
            gate_add(shared, torch.empty((1, 1)), torch.empty((2, 129)))
