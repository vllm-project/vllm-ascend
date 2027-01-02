# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression test for the 64-bit logits-row offset in the grammar bitmask kernel.

``_apply_grammar_bitmask_kernel_impl`` resolves the absolute logits row from
``cu_num_logits`` (an int32 tensor) and indexes ``logits`` with
``logits_idx * logits_stride`` where ``logits_stride == vocab_size``. With an
int32 ``logits_idx`` the product silently wraps once
``logits_idx * vocab_size >= 2**31`` (e.g. ~14k rows at vocab=151936, reachable
in a single prefill batch), so grammar masking clobbers the wrong vocab rows --
corrupted structured-output samples, no crash.

The fix widens ``logits_idx`` to int64 at the pointer-arithmetic site. The
kernel cannot run on CPU (it needs an NPU), so this test reads the kernel
source as an AST and pins the widening. If the ``.to(tl.int64)`` is removed,
the assertion fails.
"""

import ast
import inspect

import pytest

from vllm_ascend.ops.triton.apply_grammar_bitmask import (
    _apply_grammar_bitmask_kernel_impl,
)


def _kernel_node() -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(_apply_grammar_bitmask_kernel_impl))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "_apply_grammar_bitmask_kernel_impl"
        ):
            return node
    raise AssertionError("kernel not found")


def _stride_multiplies(func: ast.FunctionDef) -> list[ast.BinOp]:
    """Every ``<x> * logits_stride`` (or reverse) multiply in the kernel."""
    out = []
    for node in ast.walk(func):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
            continue
        if "logits_stride" in (ast.unparse(node.left), ast.unparse(node.right)):
            out.append(node)
    return out


def _is_to_int64_call(expr: ast.expr) -> bool:
    """True when expr is a ``.to(...)`` attribute call."""
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "to"
    )


def test_logits_row_offset_is_widened_to_int64() -> None:
    """The ``logits_idx * logits_stride`` multiply must widen logits_idx to int64.

    Without the widening, ``logits_idx * vocab_size`` overflows int32 once the
    batch exceeds ~2**31 / vocab_size rows, so grammar masking addresses the
    wrong logits row. Static check only: the kernel runs on an NPU, not CPU.
    """
    func = _kernel_node()
    multiplies = _stride_multiplies(func)
    assert multiplies, (
        "expected a `logits_idx * logits_stride` pointer offset; if the "
        "stride or index was renamed, update this test."
    )
    for mul in multiplies:
        other = mul.left if ast.unparse(mul.right) == "logits_stride" else mul.right
        assert _is_to_int64_call(other), (
            "_apply_grammar_bitmask_kernel_impl: the non-stride operand of "
            f"`{ast.unparse(mul)}` must be widened via `.to(tl.int64)` to "
            "avoid int32 overflow of `logits_idx * vocab_size` for large "
            "prefill batches."
        )


def test_no_bare_logits_idx_times_stride() -> None:
    """No ``logits_idx * logits_stride`` (or reverse) without int64 widening.

    Catches a partial revert that re-introduces the bare int32 multiply even if
    another widened multiply exists elsewhere in the kernel.
    """
    func = _kernel_node()
    bare = [
        f"{ast.unparse(m.left)} * {ast.unparse(m.right)}"
        for m in _stride_multiplies(func)
        if not _is_to_int64_call(
            m.left if ast.unparse(m.right) == "logits_stride" else m.right
        )
    ]
    assert not bare, (
        "_apply_grammar_bitmask_kernel_impl: bare int32 `logits_idx * "
        f"logits_stride` multiply without `.to(tl.int64)` widening: {bare}."
    )
