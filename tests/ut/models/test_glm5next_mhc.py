# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import SimpleNamespace

import pytest
import torch
import torch_npu
from torch import nn
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch
from vllm.model_executor.model_loader.utils import process_weights_after_loading

from vllm_ascend.device.device_op import A5DeviceAdaptor, Ascend310PDeviceAdaptor, BaseDeviceAdaptor
from vllm_ascend.models.glm5next import model as glm_model
from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer, Glm5NextForCausalLM, Glm5NextModel
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod


def _mhc_layer(post_scale=2.0):
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.n = 4
    layer._use_mega_mhc = False
    layer.mhc_sinkhorn_iterations = 20
    layer.rms_norm_eps = 1e-6
    layer.hc_eps = 2e-6
    layer.mhc_post_mult_value = post_scale
    return layer


def _norm(weight, eps=1e-5):
    norm = nn.Module()
    norm.weight = nn.Parameter(weight)
    norm.variance_epsilon = eps
    return norm


def _rms_norm(x, weight, epsilon):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(x.dtype)


@pytest.mark.parametrize(("post_scale", "iterations"), [(2.0, 20), (1.5, 20), (2.0, 0)])
@pytest.mark.parametrize("with_norm", [False, True])
def test_mhc_native_ops_preserve_deferred_mixing_and_input_norm(monkeypatch, post_scale, iterations, with_norm):
    layer = _mhc_layer(post_scale)
    layer.mhc_sinkhorn_iterations = iterations
    torch.manual_seed(0)
    residual = torch.randn(3, 4, 8).bfloat16()
    original = residual.clone()
    fn = torch.randn(24, 32) * 0.1
    scale = torch.tensor([0.5, 0.6, 0.7])
    base = torch.randn(24) * 0.1
    weight = torch.linspace(0.5, 1.5, 8).bfloat16() if with_norm else None
    norm_eps = 1e-5
    norm = _norm(weight, norm_eps) if with_norm else None

    def native_pre(x, fn, scale, base, hc_mult, iters, rms_eps, hc_eps):
        assert hc_mult == 4 and iters == max(layer.mhc_sinkhorn_iterations, 1)
        post, comb, y = mhc_pre_torch(x, fn, scale, base, rms_eps, hc_eps, hc_eps, 2.0, iters)
        return y, post.squeeze(-1), comb

    def native_post(x, residual, post, comb):
        assert post.ndim == 3 and residual.ndim == 4
        return mhc_post_torch(x, residual, post.unsqueeze(-1), comb)

    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_pre_v2", native_pre, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_hc_post", native_post, raising=False)
    monkeypatch.setattr(torch_npu, "npu_rms_norm", lambda x, weight, epsilon: (_rms_norm(x, weight, epsilon), None))

    expected_post, expected_comb, expected_y = mhc_pre_torch(
        residual,
        fn,
        scale,
        base,
        layer.rms_norm_eps,
        layer.hc_eps,
        layer.hc_eps,
        post_scale,
        layer.mhc_sinkhorn_iterations,
    )
    if with_norm:
        expected_y = _rms_norm(expected_y, weight, norm_eps)
    post, comb, y = layer.hc_pre(residual, fn, scale, base, norm=norm)
    for actual, expected in zip((post, comb, y), (expected_post, expected_comb, expected_y)):
        torch.testing.assert_close(actual, expected)

    mixed = mhc_post_torch(expected_y, residual, expected_post, expected_comb)
    next_post, next_comb, next_y = mhc_pre_torch(
        mixed,
        fn,
        scale,
        base,
        layer.rms_norm_eps,
        layer.hc_eps,
        layer.hc_eps,
        post_scale,
        layer.mhc_sinkhorn_iterations,
    )
    if with_norm:
        next_y = _rms_norm(next_y, weight, norm_eps)
    actual = layer.hc_post_pre(y, residual, post, comb, fn, scale, base, norm=norm)
    for value, expected in zip(actual, (mixed, next_post, next_comb, next_y)):
        torch.testing.assert_close(value, expected)
    torch.testing.assert_close(residual, original)


def test_mega_mhc_post_pre_maps_glm_inputs_and_outputs(monkeypatch):
    monkeypatch.setattr(glm_model, "DeviceOperator", A5DeviceAdaptor)
    layer = _mhc_layer()

    x = torch.randn(3, 8).bfloat16()
    residual = torch.randn(3, 4, 8).bfloat16()
    post = torch.randn(3, 4, 1)
    comb = torch.randn(3, 4, 4)
    fn = torch.randn(24, 32)
    scale = torch.tensor([0.5, 0.6, 0.7])
    base = torch.randn(24)
    norm_weight = torch.linspace(0.5, 1.5, 8).bfloat16()
    norm_eps = 1e-5
    expected = (
        torch.randn_like(residual),
        torch.randn_like(post),
        torch.randn_like(comb),
        torch.randn_like(x),
    )
    captured = {}

    layer._use_mega_mhc = True

    def mega_mhc(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return (*expected[:3], None, expected[3], None, None)

    monkeypatch.setitem(sys.modules, "cann_ops_transformer.ops", SimpleNamespace(mega_mhc=mega_mhc))
    monkeypatch.setattr(layer, "hc_post", lambda *args: pytest.fail("legacy hc_post should not be called"))
    monkeypatch.setattr(layer, "hc_pre", lambda *args, **kwargs: pytest.fail("legacy hc_pre should not be called"))

    norm = _norm(norm_weight, norm_eps)
    A5DeviceAdaptor.prepare_mhc_norm(norm)
    scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = 0
    linear = SimpleNamespace(quant_method=SimpleNamespace(quant_method=scheme), weight=None, weight_scale=None)
    actual = layer.hc_post_pre(x, residual, post, comb, fn, scale, base, norm=norm, norm_linear=linear)

    # The dense FFN must consume the unquantized result through its regular MXFP8 input path.
    quantized = torch.empty_like(x, dtype=torch.float8_e4m3fn)

    def quantize(value, **kwargs):
        assert value is expected[3] and value.dtype == torch.bfloat16
        return quantized, torch.ones(1)

    monkeypatch.setattr(torch_npu, "npu_dynamic_mx_quant", quantize, raising=False)
    monkeypatch.setattr(torch_npu, "npu_quant_matmul", lambda value, *args, **kwargs: value, raising=False)
    assert scheme.apply(linear, actual[3]) is quantized

    assert all(a is b for a, b in zip(actual, expected, strict=True))
    args = captured["args"]
    assert all(a is b for a, b in zip(args, (x, residual, post, fn, scale, base, norm._mhc_weight_fp32), strict=True))
    torch.testing.assert_close(args[-1], norm_weight.float())
    assert captured["kwargs"].pop("comb_res_mix") is comb
    assert captured["kwargs"] == {
        "rms_norm_eps": norm_eps,
        "hc_norm_eps": layer.rms_norm_eps,
        "hc_pre_eps": layer.hc_eps,
        "inner_precise": 1,
        "hc_mult": layer.n,
        "hc_post_scale": layer.mhc_post_mult_value,
        "sinkhorn_eps": layer.hc_eps,
        "num_sinkhorn_iters": 20,
        "output_mode": 0,
    }


@pytest.mark.parametrize(
    ("adapter", "with_norm", "x_dtype"),
    [
        (BaseDeviceAdaptor, True, torch.bfloat16),
        (Ascend310PDeviceAdaptor, True, torch.bfloat16),
        (A5DeviceAdaptor, False, torch.bfloat16),
        (A5DeviceAdaptor, True, torch.bfloat16),
        (A5DeviceAdaptor, True, torch.float16),
        (A5DeviceAdaptor, True, torch.float32),
    ],
)
def test_mega_mhc_post_pre_preserves_legacy_fallback(monkeypatch, adapter, with_norm, x_dtype):
    monkeypatch.setattr(glm_model, "DeviceOperator", adapter)
    layer = _mhc_layer()
    # Even at DeepSeek's hidden size, GLM has no pre mix for HcPostPreNorm.
    hidden = 5120 if adapter is BaseDeviceAdaptor else 8
    x = torch.randn(3, hidden, dtype=x_dtype)
    residual = torch.randn(3, 4, hidden, dtype=x_dtype)
    post = torch.randn(3, 4, 1)
    comb = torch.randn(3, 4, 4)
    fn = torch.randn(24, 4 * hidden)
    scale = torch.tensor([0.5, 0.6, 0.7])
    base = torch.randn(24)
    norm = _norm(torch.randn(hidden).bfloat16()) if with_norm else None
    linear = nn.Identity()
    expected = (residual.clone(), post.clone(), comb.clone(), x.clone())
    calls = []

    def legacy_post(*args):
        calls.append("post")
        return expected[0]

    def legacy_pre(*args, **kwargs):
        calls.append("pre")
        assert kwargs["norm"] is norm
        assert kwargs["norm_linear"] is linear
        return expected[1:]

    monkeypatch.setattr(layer, "hc_post", legacy_post)
    monkeypatch.setattr(layer, "hc_pre", legacy_pre)
    layer._use_mega_mhc = True
    monkeypatch.setattr(BaseDeviceAdaptor, "_hc_post_pre_norm", lambda *args, **kw: pytest.fail("GLM has no pre mix"))

    # On A5, exercise a missing cache for BF16 and an incompatible dtype with a valid cache.
    if norm is not None and x_dtype != torch.bfloat16:
        adapter.prepare_mhc_norm(norm)
    actual = layer.hc_post_pre(x, residual, post, comb, fn, scale, base, norm=norm, norm_linear=linear)

    assert all(actual_value is expected_value for actual_value, expected_value in zip(actual, expected))
    assert calls == ["post", "pre"]


@pytest.mark.parametrize("case", ["disabled", "empty", "strided", "zero_iterations"])
def test_mega_mhc_rejects_invalid_dispatch_even_with_cached_weight(monkeypatch, case):
    monkeypatch.setattr(glm_model, "DeviceOperator", A5DeviceAdaptor)
    layer = _mhc_layer()
    layer._use_mega_mhc = case != "disabled"
    layer.mhc_sinkhorn_iterations = 0 if case == "zero_iterations" else 20
    norm = _norm(torch.ones(16))
    A5DeviceAdaptor.prepare_mhc_norm(norm)
    x = torch.zeros((0 if case == "empty" else 2, 16), dtype=torch.bfloat16)
    if case == "strided":
        x = x.T.contiguous().T
    residual = x.new_empty(x.shape[0], 4, 16)
    post = torch.empty(x.shape[0], 4, 1)
    comb = torch.empty(x.shape[0], 4, 4)
    linear = nn.Identity()
    monkeypatch.setattr(layer, "hc_post", lambda *args: residual)

    def pre(*args, **kwargs):
        assert kwargs["norm_linear"] is linear
        return post, comb, x

    monkeypatch.setattr(layer, "hc_pre", pre)
    actual = layer.hc_post_pre(
        x, residual, post, comb, torch.empty(24, 64), torch.ones(3), torch.zeros(24), norm, linear
    )
    assert actual[-1] is x


def test_mega_mhc_fp32_norm_buffers_refresh_in_place(monkeypatch):
    monkeypatch.setattr(glm_model, "DeviceOperator", A5DeviceAdaptor)
    layer = _mhc_layer()
    layer.mhc = True
    layer.hidden_size = 8
    layer.hc_attn_fn = nn.Parameter(torch.empty(24, 32))
    layer.input_layernorm = _norm(torch.linspace(0.5, 1.5, 8).bfloat16())
    layer.post_attention_layernorm = _norm(torch.linspace(1.5, 2.5, 8).bfloat16())
    probes = []

    def probe(**kwargs):
        probes.append(kwargs["device"])
        return None

    monkeypatch.setattr(A5DeviceAdaptor, "cann_megamhc_fallback_reason", staticmethod(probe))
    model = Glm5NextModel.__new__(Glm5NextModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList([layer])
    model._active_layers = model.layers
    model.config = SimpleNamespace(mhc=True)
    model._mhc_dtype = torch.bfloat16
    model._mega_mhc_probe_device = None
    causal = Glm5NextForCausalLM.__new__(Glm5NextForCausalLM)
    nn.Module.__init__(causal)
    causal.model = model
    config = SimpleNamespace(dtype=torch.bfloat16, quantization=None, word_embeddings_untied_by_checkpoint=False)

    process_weights_after_loading(causal, config, torch.device("cpu"))
    assert probes == [layer.hc_attn_fn.device]

    input_cached = layer.input_layernorm._mhc_weight_fp32
    post_cached = layer.post_attention_layernorm._mhc_weight_fp32
    assert input_cached.dtype == torch.float32
    assert post_cached.dtype == torch.float32
    torch.testing.assert_close(input_cached, layer.input_layernorm.weight.float())
    torch.testing.assert_close(post_cached, layer.post_attention_layernorm.weight.float())
    assert "input_layernorm._mhc_weight_fp32" not in layer.state_dict()
    assert "post_attention_layernorm._mhc_weight_fp32" not in layer.state_dict()
    input_ptr = input_cached.data_ptr()
    post_ptr = post_cached.data_ptr()

    with torch.no_grad():
        layer.input_layernorm.weight.copy_(torch.linspace(2.5, 3.5, 8).bfloat16())
        layer.post_attention_layernorm.weight.copy_(torch.linspace(3.5, 4.5, 8).bfloat16())
    process_weights_after_loading(causal, config, torch.device("cpu"))
    assert probes == [layer.hc_attn_fn.device]

    assert layer.input_layernorm._mhc_weight_fp32 is input_cached
    assert layer.post_attention_layernorm._mhc_weight_fp32 is post_cached
    assert input_cached.data_ptr() == input_ptr
    assert post_cached.data_ptr() == post_ptr
    torch.testing.assert_close(input_cached, layer.input_layernorm.weight.float())
    torch.testing.assert_close(post_cached, layer.post_attention_layernorm.weight.float())

    layer.input_layernorm.weight = nn.Parameter(torch.tensor([3.0]))
    layer.post_attention_layernorm._mhc_weight_fp32 = torch.empty(16)[::2]
    process_weights_after_loading(causal, config, torch.device("cpu"))
    torch.testing.assert_close(layer.input_layernorm._mhc_weight_fp32, torch.tensor([3.0]))
    assert layer.post_attention_layernorm._mhc_weight_fp32.is_contiguous()


def test_mega_mhc_startup_log_reports_eligibility_and_fallback(monkeypatch):
    messages = []
    monkeypatch.setattr(glm_model.logger, "info", lambda message, *args: messages.append(message % args))
    layers = [
        SimpleNamespace(mhc=True, _use_mega_mhc=True, _mega_mhc_fallback_reason=None),
        SimpleNamespace(mhc=True, _use_mega_mhc=False, _mega_mhc_fallback_reason="test fallback"),
        SimpleNamespace(mhc=False),
    ]

    glm_model._log_mega_mhc_status(layers)

    assert any("MegaMhc eligible for 1/2 GLM mHC layers" in message for message in messages)
    assert any("BF16 inputs and cached FP32 norm weights" in message for message in messages)
    assert any("test fallback" in message for message in messages)

    messages.clear()
    glm_model._log_mega_mhc_status([SimpleNamespace(mhc=False)])
    assert not messages
