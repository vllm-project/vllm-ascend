# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import pytest
import torch

import vllm_ascend.ops.triton.fla.fused_qkvzba_split_reshape as qkvzba_mod


class _FakeKernel:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@pytest.fixture()
def fake_qkvzba_kernel(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(qkvzba_mod, "fused_qkvzba_split_reshape_cat_kernel", fake)
    monkeypatch.setattr(qkvzba_mod, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(qkvzba_mod, "get_vectorcore_num", lambda: 40)
    monkeypatch.setattr(qkvzba_mod, "get_ub_size_bytes", lambda: 192 * 1024)
    return fake


@pytest.mark.parametrize("total_rows", [1, 3, 4, 8, 16, 17, 63, 64, 100, 128, 512, 2048])
@pytest.mark.parametrize(
    "num_heads_qk,num_heads_v,head_qk,head_v,elem_size",
    [
        (16, 128, 512, 512, 2),
        (16, 128, 512, 512, 4),
        (8, 32, 128, 64, 2),
        (8, 32, 128, 64, 4),
        (6, 18, 96, 48, 2),
        (4, 24, 128, 512, 4),
    ],
)
def test_select_qkvzba_tiling_invariants(total_rows, num_heads_qk, num_heads_v, head_qk, head_v, elem_size):
    v_heads_per_qk = num_heads_v // num_heads_qk
    v_dim_per_qk = v_heads_per_qk * head_v
    head_qk_block = qkvzba_mod.triton.next_power_of_2(head_qk)
    v_dim_block = qkvzba_mod.triton.next_power_of_2(v_dim_per_qk)
    v_heads_block = qkvzba_mod.triton.next_power_of_2(v_heads_per_qk)
    ub_bytes = 192 * 1024

    grid_size, rows_per_iter, total_tasks = qkvzba_mod._select_qkvzba_tiling(
        total_rows=total_rows,
        num_heads_qk=num_heads_qk,
        num_heads_v=num_heads_v,
        head_qk_block=head_qk_block,
        v_dim_block=v_dim_block,
        v_heads_block=v_heads_block,
        qkvz_elem_size=elem_size,
        ba_elem_size=elem_size,
        num_vectorcore=40,
        ub_bytes=ub_bytes,
    )
    assert _is_power_of_2(rows_per_iter)
    assert 1 <= rows_per_iter <= qkvzba_mod.MAX_ROWS_PER_ITER
    assert 1 <= grid_size <= 40
    assert grid_size <= total_tasks
    # Padded tile allocation must stay within the 1/4 UB budget (or rows_per_iter == 1 minimum).
    peak_padded_row = max(max(head_qk_block, v_dim_block) * elem_size, v_heads_block * elem_size)
    assert rows_per_iter == 1 or rows_per_iter * peak_padded_row <= ub_bytes // qkvzba_mod._UB_BUDGET_DIVISOR
    if total_rows == 1:
        # Decode B=1 must fan out across all Q/K heads rather than stalling on 1 core.
        assert grid_size == min(40, num_heads_qk)
        assert rows_per_iter == 1


def test_zero_rows_returns_empty_without_device_init_or_launch(monkeypatch):
    fake = _FakeKernel()
    monkeypatch.setattr(qkvzba_mod, "fused_qkvzba_split_reshape_cat_kernel", fake)
    monkeypatch.setattr(
        qkvzba_mod,
        "init_device_properties_triton",
        lambda: pytest.fail("empty batch should not initialize device properties"),
    )

    qkvz = torch.empty((0, 16 * (512 * 2 + 8 * 512 * 2)), dtype=torch.bfloat16)
    ba = torch.empty((0, 16 * 16), dtype=torch.bfloat16)
    mixed_qkv, z, b, a = qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz, ba, 16, 128, 512, 512)

    assert len(fake.launches) == 0
    assert mixed_qkv.shape == (0, 16 * 512 * 2 + 128 * 512)
    assert z.shape == (0, 128, 512)
    assert b.shape == (0, 128)
    assert a.shape == (0, 128)


def test_launch_uses_multibuffer_and_head_parallel_grid(fake_qkvzba_kernel):
    qkvz = torch.zeros((4, 16 * (512 * 2 + 8 * 512 * 2)), dtype=torch.bfloat16)
    ba = torch.zeros((4, 16 * 16), dtype=torch.bfloat16)
    qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz, ba, 16, 128, 512, 512)

    assert len(fake_qkvzba_kernel.launches) == 1
    grid, _args, kwargs = fake_qkvzba_kernel.launches[0]
    assert grid == (40,)
    assert kwargs["multibuffer"] is True


def test_strided_row_views_avoid_copy_and_nonunit_inner_copies(fake_qkvzba_kernel):
    qkvz_dim = 8 * (128 * 2 + 4 * 64 * 2)
    ba_dim = 8 * 8
    qkvz_view = torch.zeros((4, qkvz_dim + 32), dtype=torch.bfloat16)[:, :qkvz_dim]
    ba_view = torch.zeros((4, ba_dim + 16), dtype=torch.bfloat16)[:, :ba_dim]
    assert not qkvz_view.is_contiguous() and qkvz_view.stride(-1) == 1

    qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz_view, ba_view, 8, 32, 128, 64)

    assert len(fake_qkvzba_kernel.launches) == 1
    _grid, _args, kwargs = fake_qkvzba_kernel.launches[0]
    assert kwargs["mixed_qkvz"] is qkvz_view
    assert kwargs["mixed_ba"] is ba_view
    assert kwargs["qkvz_row_stride"] == qkvz_dim + 32
    assert kwargs["ba_row_stride"] == ba_dim + 16

    # Non-unit inner stride must materialize a contiguous copy before launch.
    qkvz_nonunit = torch.zeros((4, qkvz_dim * 2), dtype=torch.bfloat16)[:, ::2]
    ba_nonunit = torch.zeros((4, ba_dim * 2), dtype=torch.bfloat16)[:, ::2]
    assert qkvz_nonunit.stride(-1) == 2 and ba_nonunit.stride(-1) == 2

    qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz_nonunit, ba_nonunit, 8, 32, 128, 64)

    assert len(fake_qkvzba_kernel.launches) == 2
    _grid, _args, kwargs2 = fake_qkvzba_kernel.launches[1]
    assert kwargs2["mixed_qkvz"] is not qkvz_nonunit
    assert kwargs2["mixed_ba"] is not ba_nonunit
    assert kwargs2["mixed_qkvz"].is_contiguous()
    assert kwargs2["mixed_ba"].is_contiguous()
    assert kwargs2["qkvz_row_stride"] == qkvz_dim
    assert kwargs2["ba_row_stride"] == ba_dim


def test_input_validation_rejects_invalid_shapes(fake_qkvzba_kernel):
    qkvz_dim = 8 * (128 * 2 + 4 * 64 * 2)
    ba_dim = 8 * 8
    qkvz = torch.zeros((4, qkvz_dim), dtype=torch.bfloat16)
    ba = torch.zeros((4, ba_dim), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="2D tensors"):
        qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz.unsqueeze(0), ba, 8, 32, 128, 64)

    with pytest.raises(ValueError, match="row counts must match"):
        qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz, ba[:2], 8, 32, 128, 64)

    with pytest.raises(ValueError, match="divisible"):
        qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz, ba, 8, 30, 128, 64)

    with pytest.raises(ValueError, match="mixed_qkvz last dimension"):
        qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz[:, :-1], ba, 8, 32, 128, 64)

    with pytest.raises(ValueError, match="mixed_ba last dimension"):
        qkvzba_mod.fused_qkvzba_split_reshape_cat(qkvz, ba[:, :-1], 8, 32, 128, 64)

    assert len(fake_qkvzba_kernel.launches) == 0
