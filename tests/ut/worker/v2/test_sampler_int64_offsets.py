# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression tests for 64-bit token-index offsets in MRV2 sampling kernels.

The sampling kernels index ``logits`` with ``token_idx * logits_stride`` where
``logits_stride == vocab_size``. With an int32 ``token_idx`` the product
silently wraps once ``token_idx * vocab_size >= 2**31`` (e.g. ~14k tokens at
vocab=151936, reachable in a single prefill batch), so the kernel reads and
writes the wrong logits rows -- corrupted samples, no crash.

The fix mirrors the already-correct kernels (``gumbel.py``,
``categorical_sample.py``): widen ``tl.program_id(0)`` to ``tl.int64`` before
it multiplies a stride. These tests pin that property by reading the kernel
source as an AST, because the kernels cannot run on CPU (they need an NPU).
If a conversion is removed, the matching assertion fails.
"""

import ast
import inspect

import pytest

from vllm_ascend.ops.triton.sample import sampling_mask
from vllm_ascend.worker.v2.sample import bad_words, gumbel, logprob, min_p, penalties

# Each entry maps a kernel function to the names of the *first* program-id
# derived index that feeds a logits-row offset. The assertion is that this
# index originates from a ``tl.program_id(0).to(tl.int64)`` call.
_KERNELS = [
    (min_p, "_min_p_kernel", "pid"),
    (penalties, "_penalties_kernel", "start"),
    (bad_words, "_bad_words_kernel", "pid"),
    (sampling_mask, "_pack_sampling_mask_kernel_ascend", "output_row"),
    (logprob, "_topk_log_softmax_kernel", "req_idx"),
    (logprob, "_ranks_kernel", "core_id"),
]


def _assign_values(func_node: ast.FunctionDef) -> dict[str, ast.expr]:
    """name -> RHS for every ``name = expr`` assignment in the function."""
    values: dict[str, ast.expr] = {}
    for node in ast.walk(func_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    values[target.id] = node.value
    return values


def _is_int64_program_id(expr: ast.expr) -> bool:
    """True when expr is ``tl.program_id(<n>).to(tl.int64)``."""
    if not isinstance(expr, ast.Call):
        return False
    if not isinstance(expr.func, ast.Attribute) or expr.func.attr != "to":
        return False
    inner = expr.func.value
    if not (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)):
        return False
    return inner.func.attr == "program_id"


def _is_int64_program_id_times(expr: ast.expr) -> bool:
    """True when expr is ``tl.program_id(<n>).to(tl.int64) * <scale>``.

    ``_penalties_kernel`` folds the widening into the stride multiply:
    ``start = tl.program_id(0).to(tl.int64) * tiles_per_worker``.
    """
    if not isinstance(expr, ast.BinOp) or not isinstance(expr.op, ast.Mult):
        return False
    return _is_int64_program_id(expr.left) or _is_int64_program_id(expr.right)


def _is_widened(expr: ast.expr) -> bool:
    return _is_int64_program_id(expr) or _is_int64_program_id_times(expr)


def _kernel_node(module: object, name: str) -> ast.FunctionDef:
    tree = ast.parse(inspect.getsource(module))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in {module.__name__}")


@pytest.mark.parametrize("module,name,index_name", _KERNELS)
def test_program_id_is_widened_to_int64(
    module: object, name: str, index_name: str
) -> None:
    """The kernel's primary row index must derive from a 64-bit program id.

    Without the ``.to(tl.int64)`` widening, ``index * vocab_size`` overflows
    int32 once the batch exceeds ~2**31 / vocab_size tokens, so the kernel
    addresses the wrong logits row. This is a static check: the kernels run on
    an NPU, not CPU.
    """
    func = _kernel_node(module, name)
    values = _assign_values(func)
    assert index_name in values, (
        f"{name}: expected a `{index_name} = ...` assignment; "
        "if the index was renamed, update this test."
    )
    assert _is_widened(values[index_name]), (
        f"{name}: `{index_name}` must be derived from "
        f"`tl.program_id(0).to(tl.int64)` to avoid int32 offset overflow; "
        f"got {ast.unparse(values[index_name])!r}."
    )


@pytest.mark.parametrize("module,name,index_name", _KERNELS)
def test_no_bare_program_id_0_assignment(
    module: object, name: str, index_name: str
) -> None:
    """No ``x = tl.program_id(0)`` without a following ``.to(tl.int64)``.

    A bare assignment is the regression we guard against: it leaves x as int32,
    and any later ``x * stride`` wraps. This catches a partial revert that
    re-introduces a bare program id even if the primary index stays widened.
    """
    func = _kernel_node(module, name)
    values = _assign_values(func)
    bare = [
        var
        for var, expr in values.items()
        if isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == "program_id"
    ]
    assert not bare, (
        f"{name}: bare `tl.program_id(0)` assigned to {bare} without "
        "`.to(tl.int64)`; widen it to avoid int32 offset overflow."
    )


def test_reference_kernels_remain_widened() -> None:
    """The already-correct kernels keep their widening.

    ``gumbel._temperature_kernel`` and ``_gumbel_sample_kernel`` are the
    reference pattern this fix follows. If they regress, the sampling path
    loses its int64 guarantee too, so pin them alongside the fix.
    """
    for name in ("_temperature_kernel", "_gumbel_sample_kernel"):
        func = _kernel_node(gumbel, name)
        values = _assign_values(func)
        # Both kernels assign ``token_idx = tl.program_id(0).to(tl.int64)``.
        widened = [v for v in values.values() if _is_widened(v)]
        assert widened, (
            f"{name}: reference kernel lost its `tl.program_id(0).to(tl.int64)` "
            "widening; the int64 offset guarantee no longer holds."
        )
