# SPDX-License-Identifier: Apache-2.0
"""Exercise the production gate call under Dynamo with profiling metadata empty."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import torch


def test_compiled_qsa_gate_uses_physical_rows_not_profiling_metadata(monkeypatch):
    # The NPU platform mock must not make Dynamo initialize a device stream.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    source = Path(__file__).resolve().parents[5] / "vllm_ascend/models/qwen4_exp/qsa.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendQwen4ExpQSAAttention")
    forward = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    gate_branch = next(
        n
        for n in forward.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Call)
        and isinstance(n.test.func, ast.Name)
        and n.test.func.id == "use_qsa_hotpath"
    )

    class CpuGate(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            is_gate_call = (isinstance(node.func, ast.Name) and node.func.id == "qsa_sigmoid_mul_") or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "qsa_sigmoid_mul_"
            )
            if is_gate_call:
                node.func = ast.Name(id="gate_cpu", ctx=ast.Load())
            return node

    gate_branch = CpuGate().visit(gate_branch)
    function = cast(
        ast.FunctionDef, ast.parse("def apply(flat_output, gate):\n    rows = flat_output.shape[0]\n").body[0]
    )
    function.body.extend([gate_branch, ast.Return(value=ast.Name(id="gated", ctx=ast.Load()))])
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))

    def gate_cpu(output, gate, live_rows):
        live = torch.arange(output.shape[0])[:, None] < live_rows
        output.copy_(torch.where(live, output * torch.sigmoid(gate), 0))

    namespace = {
        "torch": torch,
        "gate_cpu": gate_cpu,
        "use_qsa_hotpath": lambda: True,
        # Profiling/compilation has no live attention metadata. The previous
        # caller read this value and baked zero into the compiled graph.
        "self": SimpleNamespace(_num_actual_tokens=lambda: 0),
    }
    exec(compile(module, str(source), "exec"), namespace)
    compiled = torch.compile(namespace["apply"], backend="eager", fullgraph=True, dynamic=True)
    for rows in (1, 4, 17):
        output = torch.full((rows, 8), 7.0)
        if rows > 1:
            output[-1].zero_()  # Attention has already cleared graph padding.
        gate = torch.full_like(output, 0.5)
        expected = output * torch.sigmoid(gate)
        torch.testing.assert_close(compiled(output, gate), expected, rtol=0, atol=0)
