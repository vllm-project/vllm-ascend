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
    assert args[5] == s
    assert "NUM_CORES" not in kwargs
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
    assert args[5] == 64
    assert "NUM_CORES" not in kwargs
    assert kwargs["SCALE"] is False
    assert _is_power_of_2(kwargs["COL_BLOCK_SIZE"])


@pytest.mark.parametrize("half_cols", [16, 12288])
@pytest.mark.parametrize("group_list_type", [0, 1])
def test_swiglu_quant_forwards_strided_group_list_and_makes_x_contiguous(monkeypatch, half_cols, group_list_type):
    fake_1p = _FakeKernel()
    fake_2p = _FakeKernel()
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_1pass_kernel", fake_1p)
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_2pass_kernel", fake_2p)
    monkeypatch.setattr(swiglu_mod, "get_vectorcore_num", lambda: 40)

    x_noncontig = torch.zeros((8, 2 * half_cols), dtype=torch.float16)[::2]
    assert not x_noncontig.is_contiguous()
    gl_strided = torch.tensor([2, 0, 4 if group_list_type == 0 else 2, 0], dtype=torch.int32)[::2]
    assert gl_strided.stride(0) == 2

    swiglu_mod.swiglu_quant(x_noncontig, gl_strided, group_list_type=group_list_type, need_quant=True)
    target = fake_1p if half_cols <= 8192 else fake_2p
    assert len(target.launches) == 1
    _grid, args, kwargs = target.launches[0]
    assert args[0].is_contiguous()
    assert args[4] == 2
    assert args[5] == 4
    assert kwargs["NUM_EXPERTS"] == 2
    assert kwargs["GROUP_LIST_TYPE"] == group_list_type


@pytest.mark.parametrize("shape", [(0, 4096), (4, 0)])
def test_swiglu_quant_empty_dimensions_skip_launch(monkeypatch, shape):
    fake_1p = _FakeKernel()
    monkeypatch.setattr(swiglu_mod, "_swiglu_quant_1pass_kernel", fake_1p)
    monkeypatch.setattr(swiglu_mod, "get_vectorcore_num", lambda: 40)

    x = torch.empty(shape, dtype=torch.float16)
    gl = torch.tensor([0], dtype=torch.int32)
    out, scale = swiglu_mod.swiglu_quant(x, gl, group_list_type=0)

    assert out.shape == (shape[0], shape[1] // 2)
    assert scale.shape == (shape[0],)
    assert len(fake_1p.launches) == 0


def test_swiglu_quant_validation_errors():
    x = torch.zeros((4, 4096), dtype=torch.float16)
    gl = torch.tensor([4], dtype=torch.int32)
    with pytest.raises(ValueError, match="group_list_type"):
        swiglu_mod.swiglu_quant(x, gl, group_list_type=2)
    with pytest.raises(ValueError, match="group_list dtype"):
        swiglu_mod.swiglu_quant(x, torch.tensor([4], dtype=torch.float32), group_list_type=0)
    with pytest.raises(ValueError, match="even last dimension"):
        swiglu_mod.swiglu_quant(torch.zeros((4, 33), dtype=torch.float16), gl, group_list_type=0)
    with pytest.raises(ValueError, match="2D"):
        swiglu_mod.swiglu_quant(torch.zeros((2, 2, 32), dtype=torch.float16), gl, group_list_type=0)
    with pytest.raises(ValueError, match="non-empty 1D"):
        swiglu_mod.swiglu_quant(x, torch.empty((0,), dtype=torch.int32), group_list_type=0)
    with pytest.raises(ValueError, match="non-empty 1D"):
        swiglu_mod.swiglu_quant(x, torch.tensor([[2, 2]], dtype=torch.int32), group_list_type=1)
