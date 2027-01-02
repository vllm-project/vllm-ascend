# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace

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
    fp32_sentinel = object()
    _patch_cdiv(monkeypatch, chunk_delta_h_mod)
    monkeypatch.setattr(
        chunk_delta_h_mod,
        "tl",
        SimpleNamespace(float32=fp32_sentinel, bfloat16=object(), float16=object()),
    )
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
    assert kwargs["CHECKPOINT_STATE_DTYPE"] is fp32_sentinel


def test_chunk_fwd_o_handles_none_and_non_none_g(monkeypatch):
    fake = _FakeKernel()
    _patch_cdiv(monkeypatch, chunk_o_mod)
    monkeypatch.setattr(chunk_o_mod, "chunk_fwd_kernel_o", fake)

    q = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    k = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    v = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    h = torch.zeros((2, 1, 2, 64, 64), dtype=torch.float32)

    o_none = chunk_o_mod.chunk_fwd_o(q=q, k=k, v=v, h=h, g=None)
    assert o_none.shape == v.shape
    assert fake.launches[0][0] == (1, 4)
    assert fake.launches[0][2]["g"] is None

    g_bth = torch.arange(2 * 64 * 2, dtype=torch.float32).reshape(2, 64, 2)
    chunk_o_mod.chunk_fwd_o(q=q, k=k, v=v, h=h, g=g_bth)
    g_passed = fake.launches[1][2]["g"]
    assert g_passed.shape == (2, 2, 64)
    assert g_passed.is_contiguous()
    assert torch.equal(g_passed, g_bth.transpose(1, 2))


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


def test_chunk_delta_hupdate_non_varlen_and_varlen_num_decodes(monkeypatch):
    fake = _FakeKernel()
    _patch_cdiv(monkeypatch, chunk_delta_hupdate_mod)
    monkeypatch.setattr(chunk_delta_hupdate_mod, "chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64", fake)
    monkeypatch.setattr(
        chunk_delta_hupdate_mod,
        "prepare_chunk_indices",
        lambda cu, bt: torch.tensor([[0, 0], [1, 0]], dtype=torch.int64),
    )
    monkeypatch.setattr(
        chunk_delta_hupdate_mod,
        "prepare_chunk_offsets",
        lambda cu, bt: torch.tensor([0, 1, 2], dtype=torch.int64),
    )
    monkeypatch.setattr(
        chunk_delta_hupdate_mod,
        "prepare_update_chunk_offsets",
        lambda cu, bt: torch.tensor([0, 2, 4], dtype=torch.int64),
    )

    # Non-varlen with num_decodes=1 must zero batch 0 without wiping batch 1's identity.
    k = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    w = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    u = torch.zeros((2, 64, 2, 64), dtype=torch.bfloat16)
    h_update = chunk_delta_hupdate_mod.chunk_gated_delta_rule_fwd_hupdate(k=k, w=w, u=u, g=None, num_decodes=1)
    assert h_update.shape == (2, 2, 2, 64, 64)
    assert (h_update[0] == 0).all()
    torch.testing.assert_close(h_update[1, 0, 0], torch.eye(64))
    torch.testing.assert_close(h_update[1, 0, 1], torch.eye(64))

    # Varlen with num_decodes=1 zeroes the first 2 slots along dim 1 and preserves sequence 1's identity at slot 2.
    k_vl = torch.zeros((1, 128, 2, 64), dtype=torch.bfloat16)
    w_vl = torch.zeros((1, 128, 2, 64), dtype=torch.bfloat16)
    u_vl = torch.zeros((1, 128, 2, 64), dtype=torch.bfloat16)
    cu = torch.tensor([0, 64, 128], dtype=torch.int64)
    h_vl = chunk_delta_hupdate_mod.chunk_gated_delta_rule_fwd_hupdate(
        k=k_vl, w=w_vl, u=u_vl, g=None, cu_seqlens=cu, num_decodes=1
    )
    assert h_vl.shape == (1, 4, 2, 64, 64)
    assert (h_vl[0, :2] == 0).all()
    torch.testing.assert_close(h_vl[0, 2, 0], torch.eye(64))
