# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.

"""Host-side dispatch, feature-chunking, and empty-input unit tests for lightning_attn."""

from typing import Any

import pytest
import torch

import vllm_ascend.ops.triton.mamba.lightning_attn as la_module


class _FakeKernel:
    """Captures ``kernel[grid](*args, **kwargs)`` launches on CPU."""

    def __init__(self) -> None:
        self.launches: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []

    def __getitem__(self, grid: Any):
        def launch(*args: Any, **kwargs: Any) -> None:
            self.launches.append((grid, args, kwargs))

        return launch


def test_lightning_attention_npu_slices_kv_history_per_feature_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    """d > 128 chunks must each receive their own contiguous kv_history slice and
    return a concatenated KV tensor spanning the full feature dimension."""
    seen_chunks: list[tuple[tuple[int, ...], torch.Tensor]] = []

    def fake_apply(
        q1: torch.Tensor,
        k1: torch.Tensor,
        v: torch.Tensor,
        ed: torch.Tensor,
        kv_hist1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert kv_hist1.is_contiguous()
        assert kv_hist1.shape == (q1.shape[0], q1.shape[1], q1.shape[-1], v.shape[-1])
        seen_chunks.append((tuple(q1.shape), kv_hist1.clone()))
        # Encode chunk-specific output and final state to verify summation & concat.
        chunk_out = torch.full(
            (q1.shape[0], q1.shape[1], q1.shape[2], v.shape[-1]), float(q1.shape[-1]), dtype=q1.dtype
        )
        chunk_kv = torch.stack([kv_hist1, kv_hist1 + 1.0], dim=2)
        return chunk_out, chunk_kv

    monkeypatch.setattr(la_module, "lightning_attention_npu_", fake_apply)

    b, h, n, d, e = 2, 4, 16, 384, 64
    q = torch.randn(b, h, n, d)
    k = torch.randn(b, h, n, d)
    v = torch.randn(b, h, n, e)
    ed = torch.linspace(0.1, 0.4, h)
    kv_history = torch.arange(b * h * d * e, dtype=torch.float32).reshape(b, h, d, e)
    kv_orig = kv_history.clone()

    out, kv = la_module.lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=kv_history)

    assert len(seen_chunks) == 3
    for idx, (shape, seen_hist) in enumerate(seen_chunks):
        assert shape == (b, h, n, 128)
        torch.testing.assert_close(seen_hist, kv_orig[:, :, idx * 128 : (idx + 1) * 128, :])

    # Caller's kv_history must not be mutated.
    torch.testing.assert_close(kv_history, kv_orig)
    assert out.shape == (b, h, n, e)
    torch.testing.assert_close(out, torch.full_like(out, 384.0))
    assert kv.shape == (b, h, 2, d, e)
    torch.testing.assert_close(kv[:, :, 0], kv_orig)
    torch.testing.assert_close(kv[:, :, 1], kv_orig + 1.0)


def test_lightning_attention_npu_unaligned_feature_split_192(monkeypatch: pytest.MonkeyPatch) -> None:
    """d = 192 splits into [128, 64] chunks and reassembles kv on dim=3."""
    chunk_widths: list[int] = []

    def fake_apply(
        q1: torch.Tensor,
        k1: torch.Tensor,
        v: torch.Tensor,
        ed: torch.Tensor,
        kv_hist1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_widths.append(q1.shape[-1])
        assert kv_hist1.shape[2] == q1.shape[-1]
        o = torch.ones((q1.shape[0], q1.shape[1], q1.shape[2], v.shape[-1]), dtype=q1.dtype)
        kv = torch.cat([kv_hist1.unsqueeze(2), (kv_hist1 + 2.0).unsqueeze(2)], dim=2)
        return o, kv

    monkeypatch.setattr(la_module, "lightning_attention_npu_", fake_apply)

    q = torch.randn(1, 2, 8, 192)
    k = torch.randn(1, 2, 8, 192)
    v = torch.randn(1, 2, 8, 64)
    ed = torch.tensor([0.1, 0.2])

    out, kv = la_module.lightning_attention_npu(q, k, v, ed, block_size=256, kv_history=None)

    assert chunk_widths == [128, 64]
    assert out.shape == (1, 2, 8, 64)
    assert kv.shape == (1, 2, 2, 192, 64)
    torch.testing.assert_close(kv[:, :, -1], torch.full((1, 2, 192, 64), 2.0))


def test_empty_sequence_returns_without_launching_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """n == 0 must return correctly shaped empty output and preserve kv_history
    without launching any Triton kernel."""
    fakes = [_FakeKernel() for _ in range(4)]
    monkeypatch.setattr(la_module, "_fwd_diag_kernel", fakes[0])
    monkeypatch.setattr(la_module, "_fwd_kv_parallel", fakes[1])
    monkeypatch.setattr(la_module, "_fwd_kv_reduce", fakes[2])
    monkeypatch.setattr(la_module, "_fwd_none_diag_kernel", fakes[3])

    h, d, e = 4, 256, 64
    q = torch.empty((h, 0, d), dtype=torch.float32)
    k = torch.empty((h, 0, d), dtype=torch.float32)
    v = torch.empty((h, 0, e), dtype=torch.float32)
    kv_caches = torch.randn((h, d, e), dtype=torch.float32)
    kv_before = kv_caches.clone()
    slope = torch.linspace(0.1, 0.4, h)

    out = la_module.AscendLightningAttentionKernel.jit_linear_forward_prefix(q, k, v, kv_caches, slope, block_size=256)

    assert out.shape == (0, h * e)
    torch.testing.assert_close(kv_caches, kv_before)
    assert all(len(f.launches) == 0 for f in fakes)


@pytest.mark.parametrize(("e_dim", "expected_efblock"), [(16, 16), (32, 16), (64, 32), (128, 64)])
def test_efblock_tiling_launch_parameters(monkeypatch: pytest.MonkeyPatch, e_dim: int, expected_efblock: int) -> None:
    """E_FBLOCK uses e // 2 for e >= 32 and falls back to e for smaller widths."""
    f_diag, f_kv, f_red, f_nd = _FakeKernel(), _FakeKernel(), _FakeKernel(), _FakeKernel()
    monkeypatch.setattr(la_module, "_fwd_diag_kernel", f_diag)
    monkeypatch.setattr(la_module, "_fwd_kv_parallel", f_kv)
    monkeypatch.setattr(la_module, "_fwd_kv_reduce", f_red)
    monkeypatch.setattr(la_module, "_fwd_none_diag_kernel", f_nd)

    q = torch.randn(1, 2, 16, 64)
    k = torch.randn(1, 2, 16, 64)
    v = torch.randn(1, 2, 16, e_dim)
    ed = torch.tensor([0.1, 0.2]).view(1, 2, 1, 1)
    kv_hist = torch.zeros(1, 2, 64, e_dim)

    la_module.lightning_attention_npu_(q, k, v, ed, kv_hist)

    expected_num_efblock = e_dim // expected_efblock
    assert len(f_diag.launches) == 1
    assert len(f_kv.launches) == 1
    assert len(f_red.launches) == 1
    assert len(f_nd.launches) == 1
    assert f_kv.launches[0][0][2] == expected_num_efblock
    assert f_red.launches[0][0][1] == expected_num_efblock
    assert f_nd.launches[0][0][2] == expected_num_efblock
    assert f_kv.launches[0][2]["E_FBLOCK"] == expected_efblock
    assert f_red.launches[0][2]["E_FBLOCK"] == expected_efblock
    assert f_nd.launches[0][2]["E_FBLOCK"] == expected_efblock
