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
            if isinstance(node.func, ast.Attribute) and node.func.attr == "qwen4_exp_ascend_qsa_sigmoid_mul_":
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


def test_qsa_sigmoid_mul_quant_cpu_parity_and_validation():
    import pytest

    from vllm_ascend.ops.triton.qwen4_exp.gate import qsa_sigmoid_mul_quant

    torch.manual_seed(0)
    output = torch.randn((5, 64), dtype=torch.bfloat16)
    gate = torch.randn((5, 64), dtype=torch.bfloat16)
    # Row 2 is all-zero; rows 3..4 are inactive (even with NaNs).
    output[2].zero_()
    output[3:] = float("nan")
    gate[3:] = float("nan")
    # Also test tiny BF16 magnitude where amax > 0 but scale may flush near subnormal.
    output_tiny = torch.full((1, 64), 1.0, dtype=torch.bfloat16)
    gate_tiny = torch.full((1, 64), -87.0, dtype=torch.bfloat16)
    q_tiny, s_tiny = qsa_sigmoid_mul_quant(output_tiny, gate_tiny, num_actual_tokens=1)
    assert torch.isfinite(s_tiny).all()
    assert q_tiny.dtype == torch.int8
    orig_output = output.clone()
    orig_gate = gate.clone()

    q, scale = qsa_sigmoid_mul_quant(output, gate, num_actual_tokens=3)
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float32
    assert q.shape == (5, 64)
    assert scale.shape == (5,)
    # Inputs must not be mutated.
    torch.testing.assert_close(output, orig_output, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(gate, orig_gate, rtol=0, atol=0, equal_nan=True)
    # Zero row and inactive rows emit scale == 0.0 and exact 0 quant values.
    assert scale[2].item() == 0.0
    assert torch.count_nonzero(q[2]).item() == 0
    assert torch.all(scale[3:] == 0.0)
    assert torch.count_nonzero(q[3:]).item() == 0

    for r in (0, 1):
        ref_gated = (output[r].float() * torch.sigmoid(gate[r].float())).to(torch.bfloat16).float()
        ref_scale = ref_gated.abs().amax() / 127.0
        ref_q = torch.round(ref_gated / ref_scale).clamp(-127.0, 127.0).to(torch.int8)
        torch.testing.assert_close(scale[r], ref_scale, rtol=1e-6, atol=1e-7)
        assert torch.equal(q[r], ref_q)

    # Empty rows / width
    q_empty, s_empty = qsa_sigmoid_mul_quant(
        torch.empty((0, 64), dtype=torch.bfloat16),
        torch.empty((0, 64), dtype=torch.bfloat16),
        0,
    )
    assert q_empty.shape == (0, 64) and s_empty.shape == (0,)

    # Validation guards
    with pytest.raises(ValueError, match="same shape"):
        qsa_sigmoid_mul_quant(torch.empty((4, 64), dtype=torch.bfloat16), torch.empty((4, 32), dtype=torch.bfloat16), 4)
    with pytest.raises(ValueError, match="FP16 or BF16"):
        qsa_sigmoid_mul_quant(torch.empty((4, 64), dtype=torch.float32), torch.empty((4, 64), dtype=torch.float32), 4)
    with pytest.raises(ValueError, match="2048"):
        qsa_sigmoid_mul_quant(
            torch.empty((1, 2049), dtype=torch.bfloat16), torch.empty((1, 2049), dtype=torch.bfloat16), 1
        )
    with pytest.raises(ValueError, match="last dimension"):
        base = torch.empty((4, 64), dtype=torch.bfloat16)
        qsa_sigmoid_mul_quant(base[:, ::2], base[:, ::2], 4)
    with pytest.raises(ValueError, match="num_actual_tokens"):
        qsa_sigmoid_mul_quant(torch.empty((4, 64), dtype=torch.bfloat16), torch.empty((4, 64), dtype=torch.bfloat16), 5)


def test_compiled_qsa_gate_quant_dispatch(monkeypatch):
    from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput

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

    class CpuQuantGate(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and node.func.attr == "qwen4_exp_ascend_qsa_sigmoid_mul_quant":
                node.func = ast.Name(id="gate_quant_cpu", ctx=ast.Load())
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "qwen4_exp_ascend_qsa_sigmoid_mul_":
                node.func = ast.Name(id="gate_cpu", ctx=ast.Load())
            return node

    gate_branch = CpuQuantGate().visit(gate_branch)
    function = cast(
        ast.FunctionDef, ast.parse("def apply(flat_output, gate):\n    rows = flat_output.shape[0]\n").body[0]
    )
    function.body.extend([gate_branch, ast.Return(value=ast.Name(id="gated", ctx=ast.Load()))])
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))

    def gate_cpu(output, gate, live_rows):
        live = torch.arange(output.shape[0])[:, None] < live_rows
        output.copy_(torch.where(live, output * torch.sigmoid(gate), 0))

    def gate_quant_cpu(output, gate, live_rows):
        live = torch.arange(output.shape[0])[:, None] < live_rows
        gated = torch.where(live, (output.float() * torch.sigmoid(gate.float())).to(output.dtype), 0).float()
        scale = gated.abs().amax(dim=-1) / 127.0
        safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
        q = torch.round(gated / safe_scale.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
        return q, scale

    namespace = {
        "torch": torch,
        "PreparedLinearInput": PreparedLinearInput,
        "gate_cpu": gate_cpu,
        "gate_quant_cpu": gate_quant_cpu,
        "use_qsa_hotpath": lambda: True,
        "self": SimpleNamespace(_fuse_o_proj_quant=True),
    }
    exec(compile(module, str(source), "exec"), namespace)
    compiled = torch.compile(namespace["apply"], backend="eager", fullgraph=True, dynamic=True)
    for rows in (1, 4, 32, 129):
        out_t = torch.randn((rows, 64), dtype=torch.bfloat16)
        gate_t = torch.randn_like(out_t)
        res = compiled(out_t, gate_t)
        assert isinstance(res, PreparedLinearInput)
        assert res.quantized.shape == (rows, 64)
        assert res.quantized.dtype == torch.int8
        assert res.scale.shape == (rows,)
        assert res.scale.dtype == torch.float32
        assert res.output_dtype == torch.bfloat16
