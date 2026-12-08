# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise KDA fusion selectors without loading an NPU extension."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def setup():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/kimi_kda.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selector = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_try_rank_local_fused_norm"
    )
    output = torch.zeros((1, 7, 12, 128), dtype=torch.bfloat16)
    fused = Mock(return_value=torch.ones_like(output), out=Mock())
    ops = SimpleNamespace(fused_transpose_gated_rmsnorm=fused)
    norm = SimpleNamespace(weight=torch.ones(128), eps=1e-6)
    layer = SimpleNamespace(o_norm=norm, prefix="kda")
    meta = SimpleNamespace(num_prefills=0)
    runtime = SimpleNamespace(Tensor=torch.Tensor, bfloat16=torch.bfloat16, float32=torch.float32)
    runtime.ops = SimpleNamespace(_C_ascend=ops)
    scope = {
        "torch": runtime,
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={"kda": meta}),
    }
    exec(compile(ast.Module(body=[selector], type_ignores=[]), str(path), "exec"), scope)
    x = SimpleNamespace(dtype=torch.bfloat16, shape=output.shape)
    gate = torch.zeros_like(output[0])
    run_selector = scope[selector.name]
    assert callable(run_selector)

    def run(gate_input: torch.Tensor = gate):
        return run_selector(layer, x, gate_input, output)

    return SimpleNamespace(run=run, fused=fused, ops=ops, layer=layer, meta=meta, x=x, gate=gate, output=output)


def test_rank_local_uses_out(setup):
    assert setup.run()
    args = setup.fused.out.call_args.args
    assert args[0] is setup.x
    assert args[1].data_ptr() == setup.gate.data_ptr()
    assert args[1].shape == setup.output.shape
    assert args[2] is setup.layer.o_norm.weight
    assert args[3:6] == (7, 1e-6, False)
    assert args[6] is setup.output
    setup.fused.assert_not_called()


def test_rank_local_uses_allocation_when_out_is_unavailable(setup):
    setup.fused.out = None
    assert setup.run()
    setup.fused.assert_called_once()
    assert setup.fused.call_args.args[3:] == (7, 1e-6)
    assert torch.equal(setup.output, setup.fused.return_value)


@pytest.mark.parametrize("reason", ["operator unavailable", "prefill", "norm dtype", "gate dtype"])
def test_rank_local_declines_unsupported_input(setup, reason):
    gate = setup.gate
    if reason == "operator unavailable":
        del setup.ops.fused_transpose_gated_rmsnorm
    elif reason == "prefill":
        setup.meta.num_prefills = 1
    elif reason == "norm dtype":
        setup.x.dtype = torch.float16
    else:
        gate = gate.half()

    assert not setup.run(gate)
    setup.fused.assert_not_called()
    setup.fused.out.assert_not_called()


@pytest.mark.parametrize(
    ("unsupported", "use_fused_norm"),
    [
        (None, True),
        ("no gate exchange", False),
        ("output TP size", False),
        ("output width", False),
        ("unsharded output input", False),
        ("output implementation", False),
        ("head dimension", False),
        ("heads per rank", False),
        ("input dtype", False),
        ("weight dtype", False),
        ("operator unavailable", False),
    ],
)
def test_local_tp_fused_norm_selector(unsupported, use_fused_norm):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/kimi_kda.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    predicates = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute) and target.attr == "_local_tp_fused_norm_layout_supported":
                    predicates["layout"] = compile(ast.Expression(node.value), str(path), "eval")
                elif isinstance(target, ast.Name) and target.id == "use_fused_norm":
                    predicates["dispatch"] = compile(ast.Expression(node.value), str(path), "eval")

    class OutputProjection(SimpleNamespace):
        pass

    gate_layout = SimpleNamespace(
        size=1 if unsupported == "no gate exchange" else 8,
        heads=24 if unsupported == "heads per rank" else 12,
        width=1536,
    )
    o_proj = OutputProjection(
        input_is_parallel=unsupported != "unsharded output input",
        tp_size=4 if unsupported == "output TP size" else 8,
        input_size_per_partition=3072 if unsupported == "output width" else 1536,
    )
    layer = SimpleNamespace(
        head_dim=64 if unsupported == "head dimension" else 128,
        gate_layout=gate_layout,
        o_proj=o_proj,
        o_norm=SimpleNamespace(
            weight=SimpleNamespace(dtype=torch.float16 if unsupported == "weight dtype" else torch.float32)
        ),
    )
    scope = {
        "self": layer,
        "torch": torch,
        "hidden": SimpleNamespace(dtype=torch.float16 if unsupported == "input dtype" else torch.bfloat16),
        "fused_norm": None if unsupported == "operator unavailable" else object(),
        "gate_layout": gate_layout,
        "o_proj": o_proj,
        "OProjRowParallelOp": OutputProjection,
    }
    layer._local_tp_fused_norm_layout_supported = eval(predicates["layout"], scope)
    if unsupported == "output implementation":
        scope["o_proj"] = object()
    assert eval(predicates["dispatch"], scope) is use_fused_norm
