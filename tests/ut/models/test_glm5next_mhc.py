# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch
import torch_npu
from torch import nn
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer
from vllm_ascend.ops.triton import glm5_next_mhc as mhc


def _rms_norm(x, weight, epsilon):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(x.dtype)


@pytest.mark.parametrize("post_scale", [2.0, 1.5])
@pytest.mark.parametrize("with_norm", [False, True])
def test_mhc_native_ops_preserve_deferred_mixing_and_input_norm(monkeypatch, post_scale, with_norm):
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.n = 4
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


def test_mhc_weight_refresh_preserves_captured_buffers():
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.mhc = True
    layer.is_mtp_layer = False
    layer._mhc_bf16_ready = False
    layer._use_split_k = False
    for name in ("attn", "ffn"):
        layer.register_parameter(f"hc_{name}_fn", nn.Parameter(torch.randn(24, 4 * 4096)))
        layer.register_buffer(f"_hc_{name}_fn_bf16", None, persistent=False)
        layer.register_buffer(f"_hc_{name}_fn_kn32", None, persistent=False)

    layer.refresh_mhc_bf16_weights()
    assert not layer._mhc_bf16_ready and not list(layer.buffers())

    layer._use_split_k = True
    layer.refresh_mhc_bf16_weights()
    pointers = {k: v.data_ptr() for k, v in layer.named_buffers()}
    assert layer._mhc_bf16_ready and len(pointers) == 4
    with torch.no_grad():
        layer.hc_attn_fn.add_(1)
        layer.hc_ffn_fn.sub_(1)
    layer.refresh_mhc_bf16_weights()
    assert pointers == {k: v.data_ptr() for k, v in layer.named_buffers()}
    assert set(layer.state_dict()) == {"hc_attn_fn", "hc_ffn_fn"}
    for name in ("attn", "ffn"):
        fn = getattr(layer, f"hc_{name}_fn")
        weight = getattr(layer, f"_hc_{name}_fn_bf16")
        padded = getattr(layer, f"_hc_{name}_fn_kn32")
        assert fn.dtype == torch.float32
        assert weight.dtype == padded.dtype == torch.bfloat16
        assert torch.equal(weight, fn.bfloat16())
        assert torch.equal(padded[:, :24], weight.t())
        assert torch.count_nonzero(padded[:, 24:]) == 0


@pytest.mark.parametrize(
    ("tokens", "dtype", "norm_eps", "ready", "compiling", "fused"),
    [
        (4, torch.bfloat16, 1e-6, True, False, True),
        (192, torch.bfloat16, 1e-6, True, False, True),
        (193, torch.bfloat16, 1e-6, True, False, False),
        (193, torch.bfloat16, 1e-6, True, True, True),
        (8, torch.float16, 1e-6, True, False, False),
        (8, torch.bfloat16, 1e-5, True, False, False),
        (8, torch.bfloat16, 1e-6, False, False, False),
    ],
)
def test_mhc_eager_and_compiled_dispatch(monkeypatch, tokens, dtype, norm_eps, ready, compiling, fused):
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.n = 4
    layer.mhc_post_mult_value = 2.0
    layer.mhc_sinkhorn_iterations = 20
    layer.rms_norm_eps = layer.hc_eps = 1e-6
    layer._mhc_bf16_ready = ready
    x = torch.empty(tokens, 4096, dtype=dtype, device="meta")
    res = x.new_empty((tokens, 4, 4096))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(layer, "hc_post", lambda *args: res)
    monkeypatch.setattr(layer, "hc_pre", lambda *args, **kwargs: (None, None, x))
    # Only the custom op can check the runtime value of a symbolic token count.
    record_op = Mock(return_value=(res, None, None, x))
    monkeypatch.setattr(torch.ops.vllm, "glm5next_mhc_post_pre_rmsnorm", record_op, raising=False)
    layer.hc_post_pre(x, res, None, None, None, None, None, x[0], norm_eps, x, x)
    assert record_op.call_count == int(fused)


@pytest.mark.parametrize(
    ("tokens", "path"), [(1, "vector"), (4, "vector"), (5, "cube"), (192, "cube"), (193, "native")]
)
def test_mhc_runtime_dispatch(monkeypatch, tokens, path):
    x = torch.empty(tokens, 4096, dtype=torch.bfloat16, device="meta")
    residual = x.new_empty((tokens, 4, 4096))
    post = torch.empty(tokens, 4, 1, device="meta")
    comb = torch.empty(tokens, 4, 4, device="meta")
    fn = torch.empty(24, 16384, device="meta")
    packed = x.new_empty((16384, 32))
    fn16 = fn.bfloat16()
    calls = []

    def native_pre(mixed, weight, *args):
        assert weight is fn
        calls.append("native")
        return x, post.squeeze(-1), comb

    def record(launch, expected_weight):
        def wrapper(x, res, post, comb, weight, *args, **kwargs):
            assert weight is expected_weight
            calls.append(launch)
            return res, post.unsqueeze(-1), comb, x

        return wrapper

    monkeypatch.setattr(mhc, "fused_mhc_post_pre_rmsnorm_splitk", record("vector", fn16))
    monkeypatch.setattr(mhc, "fused_mhc_post_pre_rmsnorm_cube_splitk", record("cube", packed))
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", lambda *args: residual.unsqueeze(0), raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v2", native_pre, raising=False)
    monkeypatch.setattr(torch_npu, "npu_rms_norm", lambda y, *args, **kwargs: (y, None))
    inputs = (x, residual, post, comb, fn, fn16, packed, fn.new_empty(3), fn.new_empty(24), x[0], 1e-6, 1e-6, 20)
    actual = mhc._glm5next_mhc_post_pre_rmsnorm_impl(*inputs)
    fake = mhc._glm5next_mhc_post_pre_rmsnorm_fake(*inputs)
    assert calls == [path]
    for result, traced, expected in zip(actual, fake, (residual, post, comb, x)):
        assert result.shape == traced.shape == expected.shape
        assert result.dtype == traced.dtype == expected.dtype
