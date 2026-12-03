# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops import mhc as mhc_ops


def _empty_aux() -> torch.Tensor:
    return torch.empty(0, dtype=torch.float32)


def test_mhc_pre_sinkhorn_dispatches_and_unflattens(monkeypatch):
    calls = []
    x = torch.randn(3, 4, 8, dtype=torch.bfloat16)
    phi = torch.randn(24, 32, dtype=torch.float32)
    alpha = torch.randn(3, dtype=torch.float32)
    bias = torch.randn(24, dtype=torch.float32)

    hin = torch.randn(3, 8, dtype=torch.bfloat16)
    h_post = torch.randn(3, 4, dtype=torch.float32)
    h_res = torch.randn(3, 16, dtype=torch.float32)

    def fake_op(*args):
        calls.append(args)
        return (hin, h_post, h_res, _empty_aux(), _empty_aux(), _empty_aux(), _empty_aux(), _empty_aux())

    monkeypatch.setattr(mhc_ops, "_get_mhc_pre_sinkhorn_op", lambda: fake_op)

    actual_hin, actual_post, actual_res = mhc_ops.mhc_pre_sinkhorn(
        x,
        phi,
        alpha,
        bias,
        4,
        20,
        hc_eps=1e-5,
        norm_eps=1e-6,
    )
    assert len(calls) == 1
    assert calls[0] == (x, phi, alpha, bias, 4, 20, 1e-5, 1e-6, False, None)
    assert actual_hin is hin
    assert actual_post is h_post
    torch.testing.assert_close(actual_res, h_res.view(3, 4, 4))


@pytest.mark.parametrize("use_pre_mix", [True, False])
def test_mhc_pre_sinkhorn_with_pre_sets_out_flag_and_4d_shape(monkeypatch, use_pre_mix):
    calls = []
    x = torch.randn(2, 3, 4, 8, dtype=torch.float16)
    phi = torch.randn(24, 32, dtype=torch.float32)
    alpha = torch.randn(3, dtype=torch.float32)
    bias = torch.randn(24, dtype=torch.float32)
    pre_mix = torch.randn(2, 3, 4, dtype=torch.float32) if use_pre_mix else None

    hin = torch.randn(2, 3, 8, dtype=torch.float16)
    h_post = torch.randn(2, 3, 4, dtype=torch.float32)
    h_res = torch.randn(2, 3, 16, dtype=torch.float32)
    h_pre = torch.randn(2, 3, 4, dtype=torch.float32)

    def fake_op(*args):
        calls.append(args)
        return (hin, h_post, h_res, h_pre, _empty_aux(), _empty_aux(), _empty_aux(), _empty_aux())

    monkeypatch.setattr(mhc_ops, "_get_mhc_pre_sinkhorn_op", lambda: fake_op)

    actual_hin, actual_post, actual_res, actual_pre = mhc_ops.mhc_pre_sinkhorn_with_pre(
        x,
        phi,
        alpha,
        bias,
        pre_mix,
        4,
        20,
        hc_eps=2e-6,
        norm_eps=1e-6,
    )
    assert len(calls) == 1
    assert calls[0][:9] == (x, phi, alpha, bias, 4, 20, 2e-6, 1e-6, not use_pre_mix)
    assert calls[0][9] is pre_mix
    assert actual_hin is hin
    assert actual_post is h_post
    assert actual_pre is h_pre
    torch.testing.assert_close(actual_res, h_res.view(2, 3, 4, 4))


def test_mhc_post_forwards_cann_argument_order(monkeypatch):
    calls = []
    residual = torch.randn(3, 4, 8, dtype=torch.bfloat16)
    comb = torch.randn(3, 4, 4, dtype=torch.float32)
    h_out = torch.randn(3, 8, dtype=torch.bfloat16)
    h_post = torch.randn(3, 4, dtype=torch.float32)
    expected = torch.randn_like(residual)

    def fake_post(x, h_res, out, post):
        calls.append((x, h_res, out, post))
        return expected

    monkeypatch.setattr(mhc_ops, "_get_mhc_post_op", lambda: fake_post)

    actual = mhc_ops.mhc_post(residual, comb, h_out, h_post)
    assert actual is expected
    assert calls == [(residual, comb, h_out, h_post)]


def test_mhc_missing_cann_ops_transformer_raises_clear_error(monkeypatch):
    mhc_ops._get_mhc_pre_sinkhorn_op.cache_clear()
    mhc_ops._get_mhc_post_op.cache_clear()

    def fake_import_module(name, package=None):
        if name == "cann_ops_transformer":
            raise ImportError("mock missing cann_ops_transformer")
        raise AssertionError(f"Unexpected import_module call: {name}")

    monkeypatch.setattr(mhc_ops, "import_module", fake_import_module)
    try:
        with pytest.raises(RuntimeError, match="cann_ops_transformer"):
            mhc_ops._get_mhc_pre_sinkhorn_op()
        with pytest.raises(RuntimeError, match="cann_ops_transformer"):
            mhc_ops._get_mhc_post_op()
    finally:
        mhc_ops._get_mhc_pre_sinkhorn_op.cache_clear()
        mhc_ops._get_mhc_post_op.cache_clear()
