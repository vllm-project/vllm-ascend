# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import pytest
import torch

import vllm_ascend.ops.triton.activation.swiglu_quant as swiglu_mod


class _FakeKernel:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@pytest.mark.parametrize(
    "s,half_cols,expect_mb",
    [
        (1, 2048, True),
        (16, 1536, True),
        (41, 3072, True),
        (128, 4096, True),
        (64, 5120, False),
        (65, 7168, False),
        (64, 8192, False),
    ],
)
def test_swiglu_quant_1pass_dispatch(monkeypatch, s, half_cols, expect_mb):
    fake_1p = _FakeKernel()
    fake_2p = _FakeKernel()
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_1pass_kernel", fake_1p)
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_2pass_kernel", fake_2p)
    monkeypatch.setattr(swiglu_mod, "get_vectorcore_num", lambda: 40)

    x = torch.zeros((s, 2 * half_cols), dtype=torch.bfloat16)
    gl = torch.tensor([s], dtype=torch.int32)
    out, scale = swiglu_mod.swiglu_quant(x, gl, group_list_type=0, need_quant=True)

    assert out.shape == (s, half_cols)
    assert out.dtype == torch.int8
    assert scale.shape == (s,)
    assert scale.dtype == torch.float32
    assert len(fake_1p.launches) == 1
    assert len(fake_2p.launches) == 0

    grid, args, kwargs = fake_1p.launches[0]
    assert grid == (min(40, s),)
    assert args[4] == gl.stride(0)
    assert kwargs["NUM_CORES"] == min(40, s)
    assert kwargs["COL_ALIGNED"] >= half_cols
    assert kwargs["COL_ALIGNED"] % 16 == 0
    assert _is_power_of_2(kwargs["NUM_EXPERTS_ALIGN"])
    assert kwargs["multibuffer"] is expect_mb


@pytest.mark.parametrize("half_cols", [12288, 16384])
def test_swiglu_quant_2pass_large_k_dispatch(monkeypatch, half_cols):
    fake_1p = _FakeKernel()
    fake_2p = _FakeKernel()
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_1pass_kernel", fake_1p)
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_2pass_kernel", fake_2p)
    monkeypatch.setattr(swiglu_mod, "get_vectorcore_num", lambda: 40)

    x = torch.zeros((64, 2 * half_cols), dtype=torch.float16)
    gl = torch.tensor([32, 32], dtype=torch.int64)
    out, scale = swiglu_mod.swiglu_quant(x, gl, group_list_type=1, need_quant=False)

    assert out.shape == (64, half_cols)
    assert out.dtype == torch.float16
    assert scale.shape == (64,)
    assert len(fake_1p.launches) == 0
    assert len(fake_2p.launches) == 1
    grid, args, kwargs = fake_2p.launches[0]
    assert grid == (40,)
    assert args[4] == gl.stride(0)
    assert kwargs["SCALE"] is False
    assert _is_power_of_2(kwargs["COL_BLOCK_SIZE"])


def test_swiglu_quant_forwards_strided_group_list_stride(monkeypatch):
    fake_1p = _FakeKernel()
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_1pass_kernel", fake_1p)
    monkeypatch.setattr(swiglu_mod, "get_vectorcore_num", lambda: 40)

    x = torch.zeros((4, 32), dtype=torch.float16)
    gl_strided = torch.tensor([2, 0, 2, 0], dtype=torch.int32)[::2]
    assert gl_strided.stride(0) == 2

    swiglu_mod.swiglu_quant(x, gl_strided, group_list_type=1, need_quant=True)
    assert len(fake_1p.launches) == 1
    _grid, args, kwargs = fake_1p.launches[0]
    assert args[4] == 2
    assert kwargs["NUM_EXPERTS"] == 2


def test_swiglu_quant_empty_rows_skips_launch(monkeypatch):
    fake_1p = _FakeKernel()
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_1pass_kernel", fake_1p)
    monkeypatch.setattr(swiglu_mod, "get_vectorcore_num", lambda: 40)

    x = torch.empty((0, 4096), dtype=torch.float16)
    gl = torch.tensor([0], dtype=torch.int32)
    out, scale = swiglu_mod.swiglu_quant(x, gl, group_list_type=0)

    assert out.shape == (0, 2048)
    assert scale.shape == (0,)
    assert len(fake_1p.launches) == 0


def test_swiglu_quant_validation_errors():
    x = torch.zeros((4, 4096), dtype=torch.float16)
    with pytest.raises(ValueError, match="group_list_type"):
        swiglu_mod.swiglu_quant(x, torch.tensor([4], dtype=torch.int32), group_list_type=2)
    with pytest.raises(ValueError, match="group_list dtype"):
        swiglu_mod.swiglu_quant(x, torch.tensor([4], dtype=torch.float32), group_list_type=0)
