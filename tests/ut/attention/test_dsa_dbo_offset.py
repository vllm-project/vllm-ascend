# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm_ascend.attention.dsa_v1 import _dbo_ub_slice


def _ctx(ub, slices):
    return SimpleNamespace(dbo_ubatch_num=ub, dbo_slices=slices)


def test_ub_slice_absolute_start():
    slices = [[0, 3992], [3992, 7977]]
    assert _dbo_ub_slice(_ctx(0, slices)) == (0, 3992)
    assert _dbo_ub_slice(_ctx(1, slices)) == (3992, 7977)


def test_ub_slice_no_dbo():
    assert _dbo_ub_slice(SimpleNamespace()) is None
    assert _dbo_ub_slice(_ctx(0, None)) is None
