# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-JITImpl TIR lowering coverage without device allocation or kernel execution."""

import pytest

from vllm_ascend.ops.tilelang.gdn_recoverssm.commit import (
    GenericCommitJitKernel,
    GenericCommitKey,
    PlanJitKernel,
    PlanKey,
    StateCommitJitKernel,
    StateCommitKey,
)
from vllm_ascend.ops.tilelang.gdn_recoverssm.compact import CompactJitKernel, CompactKey
from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import (
    FusedVerifyJitKernel,
    FusedVerifyKey,
    SimtVerifyJitKernel,
    SimtVerifyKey,
)


def _get_tir(wrapper, key):
    inputs = wrapper.warmup_inputs(key)
    inputs.pop("compile_key")
    # Build positional launch args matching wrapper.__call__ -> kernel().get_tir(*args, key=key).
    if "tensors" in inputs:
        args = (*inputs["tensors"], *[v for k, v in inputs.items() if k != "tensors"])
    elif "inputs" in inputs:
        args = (*inputs["inputs"], *[v for k, v in inputs.items() if k != "inputs"])
    else:
        args = tuple(inputs.values())
    return wrapper.kernel().get_tir(*args, key=key)


def test_single_jitimpl_verify_and_commit_lowering_preserve_dynamic_scalars():
    tilelang = pytest.importorskip("tilelang")
    ss, rs = (8 * 16384, 16384, 128, 1), (8 * 4 * 257, 4 * 257, 257, 1)
    cases = [
        (
            FusedVerifyJitKernel(),
            FusedVerifyKey(
                "float32",
                "bfloat16",
                "int32",
                "int32",
                (1,),
                (8, 1),
                (8, 1),
                (1,),
                (1536, 128, 1),
                (1536, 128, 1),
                (1536, 128, 1),
                ss,
                rs,
                (1,),
                (1,),
                (1024, 128, 1),
                2,
                8,
                4,
                24,
                True,
                128**-0.5,
                1.0,
                20.0,
            ),
            ["rows", "pages"],
        ),
        (
            SimtVerifyJitKernel(),
            SimtVerifyKey(
                (
                    "float32",
                    "bfloat16",
                    "bfloat16",
                    "bfloat16",
                    "bfloat16",
                    "bfloat16",
                    "bfloat16",
                    "float32",
                    "float32",
                    "int32",
                    "int32",
                    "bfloat16",
                ),
                (
                    (1,),
                    (8, 1),
                    (8, 1),
                    (1,),
                    (256, 128, 1),
                    (256, 128, 1),
                    (1024, 128, 1),
                    ss,
                    rs,
                    (1,),
                    (1,),
                    (1024, 128, 1),
                ),
                2,
                8,
                4,
                8,
                48,
                True,
                128**-0.5,
                1.0,
                20.0,
            ),
            ["rows", "pages"],
        ),
        (
            PlanJitKernel(),
            PlanKey(("int32",) * 6, ((1,),) * 5, 1, 32, 4, 1024, True, True, 1),
            ["batch", "width", "table_stride0"],
        ),
        (
            CompactJitKernel(),
            CompactKey(2, 8, 4, 512, 3, 32, (1,), "int32", "bfloat16", False, 48, 1),
            ["batch", "pages"],
        ),
        (
            StateCommitJitKernel(),
            StateCommitKey(
                2, 8, 4, 32, (1,), "int32", "bfloat16", (16384, 128, 1), (4 * 257, 257, 1), False, 48, 128, 4
            ),
            ["batch", "pages"],
        ),
        (
            GenericCommitJitKernel(),
            GenericCommitKey(
                2,
                8,
                4,
                512,
                3,
                32,
                (1,),
                "int32",
                "float32",
                "bfloat16",
                (16384, 128, 1),
                (4 * 257, 257, 1),
                False,
                True,
                48,
                64,
            ),
            ["batch", "pages"],
        ),
    ]
    for wrapper, key, tail in cases:
        prim_func = _get_tir(wrapper, key)
        assert [str(p.name) for p in prim_func.params][-len(tail) :] == tail
        assert tilelang.lower(prim_func, target="ascend").kernel_source
