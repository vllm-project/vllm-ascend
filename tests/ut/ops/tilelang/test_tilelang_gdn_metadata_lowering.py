# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile frontend coverage without device allocation or kernel execution."""

import pytest

from vllm_ascend.ops.tilelang.gdn_recoverssm.metadata import align_kernel, stage_kernel


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("copy_accepted", [False, True])
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_native_stage_lowering_preserves_dynamic_counts(mapped, align, copy_accepted, dtype):
    tilelang = pytest.importorskip("tilelang")
    strides = ((2,), (2,), (2,), (2,), (14, 2), (2,), (1,), (1,), (1,), (1,), (7, 1), (1,))
    kernel = stage_kernel((dtype,) * 12, strides, 4, 8, 7, mapped, align, copy_accepted)
    artifact = tilelang.lower(kernel, target="ascend")
    assert "__simt_vf__" in artifact.kernel_source
    # Counts remain scalar PrimFunc parameters, independent of dynamic source
    # storage extents. This guards against per-batch JIT specialization.
    assert [str(p.name) for p in kernel.params][-2:] == ["batch", "sampled_rows"]


@pytest.mark.parametrize("mapped", [False, True])
def test_native_align_lowering_with_mixed_integer_types(mapped):
    tilelang = pytest.importorskip("tilelang")
    kernel = align_kernel(
        ("int64", "int32", "int32", "int32", "int32", "int32"), ((1,), (2,), (2,), (2,), (1,), (1,)), 1024, 7, mapped
    )
    artifact = tilelang.lower(kernel, target="ascend")
    assert "__simt_vf__" in artifact.kernel_source
    assert str(kernel.params[-1].name) == "count"
