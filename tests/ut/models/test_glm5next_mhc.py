# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch_npu
from torch import nn
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

from vllm_ascend.models.glm5next import model
from vllm_ascend.models.glm5next.model import Glm5NextDecoderLayer


def _rms_norm(x, weight, epsilon):
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + epsilon) * weight.float()).to(x.dtype)


@pytest.mark.parametrize("post_scale", [2.0, 1.5])
@pytest.mark.parametrize("with_norm", [False, True])
def test_mhc_native_ops_preserve_deferred_mixing_and_input_norm(monkeypatch, post_scale, with_norm):
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer.n = 4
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


@pytest.mark.parametrize(
    ("quantized", "lora", "keep_norm"), [(True, False, True), (False, False, False), (True, True, False)]
)
def test_mhc_tilelang_layer_default(monkeypatch, quantized, lora, keep_norm):
    config = SimpleNamespace(
        n_routed_experts=None,
        num_hidden_layers=1,
        mhc=True,
        rms_norm_eps=1e-5,
        hc_eps=1e-6,
        hc_sinkhorn_iters=20,
        hidden_size=4096,
        layer_types=["linear_attention"],
        mlp_layer_types=["dense"],
        hc_mult=4,
        intermediate_size=8192,
        hidden_act="silu",
        swiglu_limit=None,
    )
    hc_runtime = SimpleNamespace(
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
        cache_config=None,
        quant_config=object() if quantized else None,
        lora_config=object() if lora else None,
    )
    monkeypatch.setattr(model, "can_use_tilelang_hc", lambda *args: True)
    for name in ("Glm5NextLinearAttention", "Glm5NextMLP", "RMSNorm"):
        monkeypatch.setattr(model, name, Mock(return_value=nn.Identity()))
    warmup = Mock()
    monkeypatch.setattr(model, "register_boundary_warmup", warmup)
    with torch.device("meta"):
        layer = Glm5NextDecoderLayer(hc_runtime, config, 0)
        x = torch.empty(6, 4096, dtype=torch.bfloat16)
        gamma = torch.empty(4096, dtype=torch.bfloat16)
    warmup.assert_called_once_with(20, 1e-5, 1e-6, 1e-5, keep_norm)
    boundary = Mock(return_value=("updated", "post", "comb", "collapsed"))
    norm_quant = Mock(return_value="quantized")
    monkeypatch.setattr(torch.ops.vllm, "glm5_tilelang_hc_boundary", boundary)
    monkeypatch.setattr(model, "maybe_fused_rms_norm_quant", norm_quant)
    linear = None if lora else object()
    result = layer.hc_post_pre(x, None, None, None, None, None, None, gamma, 1e-5, linear)
    boundary.assert_called_once_with(x, None, None, None, None, None, None, gamma, 20, 1e-5, 1e-6, 1e-5, not keep_norm)
    assert result == ("updated", "post", "comb", "quantized" if keep_norm else "collapsed")
    if keep_norm:
        norm_quant.assert_called_once_with("collapsed", gamma, 1e-5, linear)
    else:
        norm_quant.assert_not_called()


def test_mhc_tilelang_single_graph_across_dispatch_boundaries():
    layer = Glm5NextDecoderLayer.__new__(Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    layer._use_tilelang_hc = True
    layer.mhc_post_mult_value = 2.0
    layer.mhc_sinkhorn_iterations = 20
    layer.rms_norm_eps = 1e-5
    layer.hc_eps = 1e-6
    graphs = []

    def record_graph(graph, inputs):
        graphs.append(graph)
        return graph.forward

    op = torch.compile(layer.hc_post_pre, backend=record_graph, dynamic=True, fullgraph=True)
    with torch.device("meta"):
        weight = torch.empty(24, 16384)
        scale = torch.empty(3)
        base = torch.empty(24)
        gamma = torch.empty(4096, dtype=torch.bfloat16)
        for rows in (6, 65, 512, 513, 4097):
            x = torch.empty(rows, 4096, dtype=torch.bfloat16)
            residual = torch.empty(rows, 4, 4096, dtype=torch.bfloat16)
            post = torch.empty(rows, 4, 1)
            comb = torch.empty(rows, 4, 4)
            outputs = op(x, residual, post, comb, weight, scale, base, gamma, 1e-5)
            for actual, expected in zip(outputs, (residual, post, comb, x), strict=True):
                assert actual.shape == expected.shape
                assert actual.dtype == expected.dtype
                assert actual.device == expected.device
    assert len(graphs) == 1
