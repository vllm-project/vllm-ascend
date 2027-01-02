# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU contract tests for the Triton swiglu_quant launcher."""

import pytest
import torch

from vllm_ascend.ops.triton.activation import swiglu_quant as swiglu_quant_mod


class _CaptureKernel:
    def __init__(self):
        self.grid = None
        self.args = None
        self.kwargs = None

    def __getitem__(self, grid):
        self.grid = grid
        return self.launch

    def launch(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs


@pytest.mark.parametrize("group_list_dtype,expected_align", [(torch.int32, 16), (torch.int64, 8)])
@pytest.mark.parametrize("group_list_type", [0, 1])
@pytest.mark.parametrize("need_quant", [True, False])
def test_swiglu_quant_launch_contract(monkeypatch, group_list_dtype, expected_align, group_list_type, need_quant):
    capture = _CaptureKernel()
    monkeypatch.setattr(swiglu_quant_mod, "_swiglu_quant_kernel", capture)
    monkeypatch.setattr(swiglu_quant_mod, "get_vectorcore_num", lambda: 40)

    x = torch.zeros((4, 256), dtype=torch.bfloat16)
    group_list = torch.tensor([2, 2], dtype=group_list_dtype)
    out, scale = swiglu_quant_mod.swiglu_quant(x, group_list, group_list_type=group_list_type, need_quant=need_quant)

    assert out.shape == (4, 128)
    assert out.dtype == (torch.int8 if need_quant else torch.bfloat16)
    assert scale.shape == (4,)
    assert scale.dtype == torch.float32
    assert capture.grid == (40,)
    assert capture.kwargs is not None
    assert capture.kwargs["TOTAL_COLS"] == 256
    assert capture.kwargs["HALF_COLS"] == 128
    assert capture.kwargs["NUM_EXPERTS"] == 2
    assert capture.kwargs["NUM_EXPERTS_ALGIN"] == expected_align
    assert capture.kwargs["GROUP_LIST_TYPE"] == group_list_type
    assert capture.kwargs["SCALE"] is need_quant


def test_swiglu_quant_rejects_invalid_inputs():
    x = torch.empty((2, 64), dtype=torch.float16)
    with pytest.raises(ValueError, match="group_list_type must be 0 or 1"):
        swiglu_quant_mod.swiglu_quant(x, torch.tensor([2], dtype=torch.int32), group_list_type=2)
    with pytest.raises(ValueError, match="group_list dtype must be torch.int32 or torch.int64"):
        swiglu_quant_mod.swiglu_quant(x, torch.tensor([2], dtype=torch.float32), group_list_type=1)
