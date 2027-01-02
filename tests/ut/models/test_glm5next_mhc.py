# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu
from torch import nn
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer
from vllm_ascend.models.glm5next.ops import mhc_ops


def _rms_norm(x, weight, epsilon):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(x.dtype)


@pytest.mark.parametrize("post_scale", [2.0, 1.5])
@pytest.mark.parametrize("with_norm", [False, True])
def test_mhc_native_ops_preserve_deferred_mixing_and_input_norm(monkeypatch, post_scale, with_norm):
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.n = 4
    # Even an eligible layer must fall back for a missing norm or a custom post multiplier.
    layer.use_deepgemm_mega_mhc = not with_norm or post_scale != 2.0
    layer._norm_mx_quant_enabled = False
    layer.mhc_sinkhorn_iterations = 20
    layer.rms_norm_eps = 1e-6
    layer.hc_eps = 1e-6
    layer.mhc_post_mult_value = post_scale
    torch.manual_seed(0)
    residual = torch.randn(3, 4, 8).bfloat16()
    original = residual.clone()
    fn = torch.randn(24, 32) * 0.1
    scale = torch.tensor([0.5, 0.6, 0.7])
    base = torch.randn(24) * 0.1
    weight = torch.linspace(0.5, 1.5, 8).bfloat16() if with_norm else None
    norm_eps = 1e-5

    def native_pre(x, fn, scale, base, hc_mult, iters, rms_eps, hc_eps):
        assert hc_mult == 4
        post, comb, y = mhc_pre_torch(x, fn, scale, base, rms_eps, hc_eps, hc_eps, 2.0, iters)
        return y, post.squeeze(-1), comb

    def native_post(x, residual, post, comb):
        assert post.ndim == 3 and residual.ndim == 4
        return mhc_post_torch(x, residual, post.unsqueeze(-1), comb)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v2", native_pre, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", native_post, raising=False)
    monkeypatch.setattr(torch_npu, "npu_rms_norm", lambda x, weight, epsilon: (_rms_norm(x, weight, epsilon), None))

    expected_post, expected_comb, expected_y = mhc_pre_torch(
        residual, fn, scale, base, layer.rms_norm_eps, layer.hc_eps, layer.hc_eps, post_scale, 20
    )
    if with_norm:
        expected_y = _rms_norm(expected_y, weight, norm_eps)
    post, comb, y = layer.hc_pre(residual, fn, scale, base, norm_weight=weight, norm_eps=norm_eps)
    for actual, expected in zip((post, comb, y), (expected_post, expected_comb, expected_y)):
        torch.testing.assert_close(actual, expected)

    mixed = mhc_post_torch(expected_y, residual, expected_post, expected_comb)
    next_post, next_comb, next_y = mhc_pre_torch(
        mixed, fn, scale, base, layer.rms_norm_eps, layer.hc_eps, layer.hc_eps, post_scale, 20
    )
    if with_norm:
        next_y = _rms_norm(next_y, weight, norm_eps)
    actual = layer.hc_post_pre(y, residual, post, comb, fn, scale, base, norm_weight=weight, norm_eps=norm_eps)
    for value, expected in zip(actual, (mixed, next_post, next_comb, next_y)):
        torch.testing.assert_close(value, expected)
    torch.testing.assert_close(residual, original)


def test_deepgemm_mhc_eligibility(monkeypatch):
    monkeypatch.setattr(mhc_ops, "HAS_TRITON", True)
    monkeypatch.setattr(mhc_ops, "supports_deepgemm_mega_mhc", lambda: True)
    assert mhc_ops.can_use_deepgemm_mhc(4, 4096, 20, torch.bfloat16)
    assert not mhc_ops.can_use_deepgemm_mhc(4, 4096, 0, torch.bfloat16)
    assert not mhc_ops.can_use_deepgemm_mhc(4, 5120, 20, torch.bfloat16)
    assert not mhc_ops.can_use_deepgemm_mhc(2, 4096, 20, torch.bfloat16)
    assert not mhc_ops.can_use_deepgemm_mhc(4, 4096, 20, torch.float16)
    monkeypatch.setattr(mhc_ops, "supports_deepgemm_mega_mhc", lambda: False)
    assert not mhc_ops.can_use_deepgemm_mhc(4, 4096, 20, torch.bfloat16)


def test_deepgemm_mhc_applies_current_pre_across_boundaries(monkeypatch):
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.use_deepgemm_mega_mhc = True
    layer.mhc_post_mult_value = 2.0
    layer.rms_norm_eps, layer.hc_eps, layer.mhc_sinkhorn_iterations = 1e-6, 1e-5, 20
    generator = torch.Generator().manual_seed(53)
    x = torch.randn(3, 4096, generator=generator).bfloat16()
    residual = torch.randn(3, 4, 4096, generator=generator).bfloat16()
    post = torch.rand(3, 4, 1, generator=generator)
    comb = torch.rand(3, 4, 4, generator=generator).softmax(-1)
    weight = torch.linspace(0.5, 1.5, 4096).bfloat16()
    scale = torch.tensor([0.5, 0.6, 0.7])
    base = torch.linspace(-1, 1, 24)
    norm_eps = 1e-4

    def shifted(x, residual, prev, post, comb, fn, scale, base, gamma, rms_eps, hc_eps, iterations):
        state = mhc_post_torch(x, residual, post.unsqueeze(-1), comb)
        next_post, next_comb, _ = mhc_pre_torch(state, fn, scale, base, rms_eps, hc_eps, hc_eps, 2.0, iterations)
        flat = state.flatten(1).float()
        logits = (flat @ fn[:4].T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
        pre = (logits * scale[0] + base[:4]).sigmoid() + hc_eps
        delayed = (state.float() * prev.unsqueeze(-1)).sum(1).bfloat16()
        return state, _rms_norm(delayed, gamma, rms_eps), next_post.squeeze(-1), next_comb, pre

    def apply_norm(state, pre, weight, eps, out):
        current = (state.float() * pre.unsqueeze(-1)).sum(1).bfloat16()
        out.copy_(_rms_norm(current, weight, eps))

    monkeypatch.setattr(mhc_ops, "mega_mhc_into", shifted)
    monkeypatch.setattr(mhc_ops, "mhc_pre_apply_norm", apply_norm)
    for _ in range(2):
        fn = torch.randn(24, 4 * 4096, generator=generator) * 0.005
        state = mhc_post_torch(x, residual, post, comb)
        p, c, y = mhc_pre_torch(state, fn, scale, base, 1e-6, 1e-5, 1e-5, 2.0, 20)
        actual = layer.hc_post_pre(x, residual, post, comb, fn, scale, base, weight, norm_eps)
        for value, expected in zip(actual, (state, p, c, _rms_norm(y, weight, norm_eps)), strict=True):
            torch.testing.assert_close(value, expected)
        residual, post, comb, x = actual
