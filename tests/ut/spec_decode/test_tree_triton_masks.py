# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Catch integer loads reaching Triton predicates without a comparison."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/spec_decode/tree"


def unsafe_masks(source):
    errors = []
    for fn in ast.parse(source).body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        raw = set()

        def integer(node, raw=raw):
            if isinstance(node, ast.Compare):
                return False
            if isinstance(node, ast.Name):
                return node.id in raw
            if isinstance(node, ast.Call):
                if ast.unparse(node.func) == "tl.load":
                    return True
                if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
                    return ast.unparse(node.args[0]) != "tl.int1" and integer(node.func.value)
                if ast.unparse(node.func) == "tl.where":
                    return any(map(integer, node.args[1:]))
            return any(map(integer, ast.iter_child_nodes(node)))

        for stmt in sorted(ast.walk(fn), key=lambda n: getattr(n, "lineno", 0)):
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        (raw.add if integer(stmt.value) else raw.discard)(target.id)
            if isinstance(stmt, ast.Call) and isinstance(stmt.func, ast.Attribute):
                index = {"load": 1, "store": 2, "where": 0}.get(stmt.func.attr)
                if index is None or ast.unparse(stmt.func.value) != "tl":
                    continue
                mask = (
                    stmt.args[index]
                    if len(stmt.args) > index
                    else next((kw.value for kw in stmt.keywords if kw.arg == "mask"), None)
                )
                if mask is not None and integer(mask):
                    errors.append((fn.name, stmt.lineno, ast.unparse(mask)))
    return errors


def test_tree_triton_mask_types():
    fixture = """def kernel(p):
    flag = tl.load(p)
    valid = flag & (x > 0)
    y = tl.load(p, valid[:, None])
    tl.store(p, y, mask=valid)
    return tl.where(valid, 1, 0)
"""
    assert len(unsafe_masks(fixture)) == 3
    assert not unsafe_masks(fixture.replace("flag = tl.load(p)", "flag = tl.load(p) != 0"))
    for path in ROOT.glob("*.py"):
        assert not (errors := unsafe_masks(path.read_text(encoding="utf-8"))), (path, errors)
