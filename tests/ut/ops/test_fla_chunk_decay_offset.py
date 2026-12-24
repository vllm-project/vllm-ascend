# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

import torch

import vllm_ascend.ops.triton.fla.chunk_delta_h as chunk_delta_h_mod
import vllm_ascend.ops.triton.fla.chunk_delta_hupdate as chunk_delta_hupdate_mod
import vllm_ascend.ops.triton.fla.chunk_o as chunk_o_mod
import vllm_ascend.ops.triton.fla.wy_fast as wy_fast_mod


class _FakeKernel:
    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            resolved_grid = grid(kwargs) if callable(grid) else grid
            self.launches.append((resolved_grid, args, kwargs))

        return launch


def _patch_cdiv(monkeypatch, module):
    monkeypatch.setattr(module.triton, "cdiv", lambda x, y: (x + y - 1) // y, raising=False)


def test_chunk_delta_h_dispatch_supports_none_g_and_no_save_new_value(monkeypatch):
    fake = _FakeKernel()
    _patch_cdiv(monkeypatch, chunk_delta_h_mod)
    monkeypatch.setattr(chunk_delta_h_mod, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", fake)

    k = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    w = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    u = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    h0 = torch.ones((2, 2, 64, 64), dtype=torch.float32)

    h, v_new, final_state = chunk_delta_h_mod.chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=None,
        initial_state=h0,
        output_final_state=True,
        save_new_value=False,
    )

    assert h.shape == (2, 1, 2, 64, 64)
    assert v_new is None
    assert final_state is not None and final_state.shape == (2, 2, 64, 64)
    assert len(fake.launches) == 1
    grid, _args, kwargs = fake.launches[0]
    assert grid == (1, 4)
    assert kwargs["g"] is None
    assert kwargs["v_new"] is None


def test_chunk_fwd_o_allows_none_g(monkeypatch):
    fake = _FakeKernel()
    _patch_cdiv(monkeypatch, chunk_o_mod)
    monkeypatch.setattr(chunk_o_mod, "chunk_fwd_kernel_o", fake)

    q = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    k = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    v = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    h = torch.zeros((2, 1, 2, 64, 64), dtype=torch.float32)

    o = chunk_o_mod.chunk_fwd_o(q=q, k=k, v=v, h=h, g=None)

    assert o.shape == v.shape
    assert len(fake.launches) == 1
    grid, _args, kwargs = fake.launches[0]
    assert grid == (1, 4)
    assert kwargs["g"] is None


def test_recompute_w_u_fwd_batched_grid_and_transposed_beta(monkeypatch):
    fake = _FakeKernel()
    _patch_cdiv(monkeypatch, wy_fast_mod)
    monkeypatch.setattr(wy_fast_mod, "recompute_w_u_fwd_kernel", fake)

    k = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    v = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    beta = torch.zeros((2, 64, 2), dtype=torch.float32)
    g_cumsum = torch.zeros((2, 2, 64), dtype=torch.float32)
    A = torch.zeros((2, 64, 2, 64), dtype=torch.float32)

    w, u = wy_fast_mod.recompute_w_u_fwd(k=k, v=v, beta=beta, g_cumsum=g_cumsum, A=A)

    assert w.shape == (2, 64, 2, 64)
    assert u.shape == v.shape
    assert len(fake.launches) == 1
    grid, _args, kwargs = fake.launches[0]
    assert grid == (1, 2)
    assert kwargs["beta"].shape == (2, 2, 64)
    assert kwargs["beta"].is_contiguous()


def test_chunk_delta_hupdate_batched_non_varlen_and_none_g(monkeypatch):
    fake = _FakeKernel()
    _patch_cdiv(monkeypatch, chunk_delta_hupdate_mod)
    monkeypatch.setattr(chunk_delta_hupdate_mod, "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64", fake)

    k = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    w = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    u = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)

    h_update = chunk_delta_hupdate_mod.chunk_gated_delta_rule_fwd_hupdate(k=k, w=w, u=u, g=None)

    assert h_update.shape == (2, 2, 2, 64, 64)
    torch.testing.assert_close(h_update[0, 0, 0], torch.eye(64))
    torch.testing.assert_close(h_update[1, 0, 1], torch.eye(64))
    assert len(fake.launches) == 1
    grid, _args, kwargs = fake.launches[0]
    assert grid == (1, 4)
    assert kwargs["g"] is None
    assert kwargs["cu_seqlens"] is None
