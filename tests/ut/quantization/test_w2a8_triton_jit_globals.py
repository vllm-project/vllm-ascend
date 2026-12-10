# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check JIT global bindings without importing a device backend.

CPU kernel emulation executes ordinary Python globals successfully, unlike the
Triton frontend. This static check covers that gap, not device compilation.
"""

import ast
import symtable
from pathlib import Path

import pytest


def non_constexpr_jit_globals(source):
    module = ast.parse(source)
    assignments = {}
    kernels = set()
    for node in module.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = node.value
        elif isinstance(node, ast.FunctionDef):
            for decorator in node.decorator_list:
                callee = decorator.func if isinstance(decorator, ast.Call) else decorator
                if ast.unparse(callee) == "triton.jit":
                    kernels.add(node.name)
    invalid = {}
    for function in symtable.symtable(source, "<kernel>", "exec").get_children():
        if function.get_name() not in kernels:
            continue
        for symbol in function.get_symbols():
            if not (symbol.is_global() and symbol.is_referenced() and symbol.get_name() in assignments):
                continue
            value = assignments[symbol.get_name()]
            if isinstance(value, ast.Call) and ast.unparse(value.func) == "tl.constexpr":
                continue
            invalid.setdefault(function.get_name(), []).append(symbol.get_name())
    return invalid


@pytest.mark.parametrize(
    "binding,parameter,invalid",
    [
        ("LIMIT = 4096", "", True),
        ("LIMIT: tl.constexpr = 4096", "", True),
        ("LIMIT = tl.constexpr(4096)", "", False),
        ("LIMIT = 4096", "LIMIT: tl.constexpr = LIMIT", False),
    ],
)
def test_global_guard_distinguishes_jit_body_from_definition_defaults(binding, parameter, invalid):
    source = f"{binding}\n@triton.jit\ndef kernel({parameter}):\n    return tl.arange(0, LIMIT)\n"
    assert non_constexpr_jit_globals(source) == ({"kernel": ["LIMIT"]} if invalid else {})


@pytest.mark.parametrize(
    "source_path",
    sorted((Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/activation").glob("w2a8*.py")),
    ids=lambda path: path.name,
)
def test_w2a8_jit_bodies_do_not_capture_plain_module_constants(source_path):
    invalid = non_constexpr_jit_globals(source_path.read_text(encoding="utf-8"))
    assert not invalid, f"Pass these globals as constexpr parameters or instantiate tl.constexpr: {invalid}"
