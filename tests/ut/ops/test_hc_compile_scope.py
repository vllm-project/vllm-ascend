# SPDX-License-Identifier: Apache-2.0

import ast
import contextvars
from pathlib import Path

import torch


def test_hc_scope_fullgraph_and_eager():
    s = (Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/hc_fused.py").read_text()
    t = ast.parse(s)
    f = next(x for x in t.body if isinstance(x, ast.FunctionDef) and x.name == "_hc_decomposed_scope_active")
    state = contextvars.ContextVar("capture", default=False)
    ns = {"torch": torch, "_in_aclgraph_capture_or_warmup": lambda: state.get()}
    exec(compile(ast.Module(body=[f], type_ignores=[]), "production_hc_guard", "exec"), ns)
    guard = ns["_hc_decomposed_scope_active"]
    assert guard() is False
    token = state.set(True)
    assert guard() is True
    state.reset(token)

    def fn(x):
        return x + 1 if guard() else x - 1

    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    assert torch.equal(compiled(torch.ones(3)), torch.full((3,), 2.0))
