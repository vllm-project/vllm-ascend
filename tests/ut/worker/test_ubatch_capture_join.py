# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from pathlib import Path

WRAPPER = (
    Path(__file__).resolve().parents[3]
    / "vllm_ascend"
    / "worker"
    / "npu_ubatch_wrapper.py"
)


def _calls(fn, name: str):
    out = []
    for n in ast.walk(fn):
        if not isinstance(n, ast.Call):
            continue
        if isinstance(n.func, ast.Name) and n.func.id == name:
            out.append(n)
        elif isinstance(n.func, ast.Attribute) and n.func.attr == name:
            out.append(n)
    return out


def test_r60_capture_joins_comm_stream_before_reading_outputs():
    tree = ast.parse(WRAPPER.read_text(encoding="utf-8"))
    fns = {
        n.name: n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    cap = fns["_capture_ubatches"]
    waits = [n for n in _calls(cap, "wait_stream") if isinstance(n.func, ast.Attribute) and n.func.attr == "wait_stream"]
    cats = _calls(cap, "_cat_ubatch_outputs")
    assert waits and cats
    wait_lines = sorted(n.lineno for n in waits)
    cat_lines = sorted(n.lineno for n in cats)
    # At least one wait_stream must happen before the per-UB outputs are concatenated.
    assert min(wait_lines) < min(cat_lines), (wait_lines, cat_lines)
