# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_ascend.models.glm5next.kda import (
    KDA_IN_PROJ_CUBE_ALIGNMENT,
    Glm5NextLinearAttention,
)


class _DummyUnquantizedLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, *, bias: bool = False, custom_op=None):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16)) if bias else None
        self.custom_op = custom_op
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x: torch.Tensor):
        return torch.nn.functional.linear(x, self.weight, self.bias), None


def _make_kda_layer(
    local_num_heads: int = 2,
    head_dim: int = 4,
    hidden_size: int = 16,
    *,
    bias: bool = False,
    custom_op=None,
) -> Glm5NextLinearAttention:
    layer = Glm5NextLinearAttention.__new__(Glm5NextLinearAttention)
    nn.Module.__init__(layer)
    layer.local_num_heads = local_num_heads
    layer.head_dim = head_dim
    layer.local_projection_size = local_num_heads * head_dim
    orig_out = 3 * layer.local_projection_size + layer.local_num_heads + 2 * layer.head_dim
    layer.in_proj_qkvbfg_a = _DummyUnquantizedLinear(orig_out, hidden_size, bias=bias, custom_op=custom_op)
    layer.f_b_proj = _DummyUnquantizedLinear(layer.local_projection_size, head_dim)
    layer.g_b_proj = _DummyUnquantizedLinear(layer.local_projection_size, head_dim)
    layer.conv1d = SimpleNamespace(weight=torch.zeros(3 * layer.local_projection_size, 1, 4, dtype=torch.float32))
    layer._merged_conv_weight = None
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    return layer


def test_kda_in_proj_cube_alignment_pads_and_preserves_output(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.models.glm5next.kda.get_current_vllm_config",
        lambda: SimpleNamespace(weight_transfer_config=None),
    )
    monkeypatch.setattr("vllm_ascend.utils.is_rl_weight_update_enabled", lambda _cfg: False)
    # 3*(2*4) + 2 + 2*4 = 34 (not a multiple of 64 -> pads to 64).
    layer = _make_kda_layer(local_num_heads=2, head_dim=4, hidden_size=16)
    orig_weight = layer.in_proj_qkvbfg_a.weight.detach().clone()
    orig_out = orig_weight.shape[0]
    assert orig_out == 34

    x = torch.randn(3, 16, dtype=torch.bfloat16)
    ref_qkv, ref_g1, ref_beta, ref_g2 = layer._input_projection(x)

    layer.process_weights_after_loading(torch.bfloat16)

    padded_weight = layer.in_proj_qkvbfg_a.weight
    assert padded_weight.shape == (KDA_IN_PROJ_CUBE_ALIGNMENT, 16)
    assert torch.equal(padded_weight[:orig_out], orig_weight)
    assert torch.equal(padded_weight[orig_out:], torch.zeros_like(padded_weight[orig_out:]))

    qkv, g1, beta, g2 = layer._input_projection(x)
    torch.testing.assert_close(qkv, ref_qkv)
    torch.testing.assert_close(g1, ref_g1)
    torch.testing.assert_close(beta, ref_beta)
    torch.testing.assert_close(g2, ref_g2)


def test_kda_in_proj_cube_alignment_noop_when_already_aligned(monkeypatch):
    monkeypatch.setattr(
        "vllm_ascend.models.glm5next.kda.get_current_vllm_config",
        lambda: SimpleNamespace(weight_transfer_config=None),
    )
    monkeypatch.setattr("vllm_ascend.utils.is_rl_weight_update_enabled", lambda _cfg: False)
    # 3*(4*4) + 4 + 2*6 = 64 -> use custom weight shape 64 directly.
    layer = _make_kda_layer(local_num_heads=2, head_dim=4, hidden_size=16)
    layer.in_proj_qkvbfg_a = _DummyUnquantizedLinear(64, 16)
    orig_param = layer.in_proj_qkvbfg_a.weight

    layer._pad_in_proj_weight_for_cube()

    assert layer.in_proj_qkvbfg_a.weight is orig_param
    assert layer.in_proj_qkvbfg_a.weight.shape == (64, 16)


@pytest.mark.parametrize("reason", ["rl_reload", "has_bias", "has_custom_op", "quantized"])
def test_kda_in_proj_cube_alignment_skips_unsupported_configs(monkeypatch, reason):
    monkeypatch.setattr(
        "vllm_ascend.models.glm5next.kda.get_current_vllm_config",
        lambda: SimpleNamespace(weight_transfer_config=None),
    )
    monkeypatch.setattr("vllm_ascend.utils.is_rl_weight_update_enabled", lambda _cfg: reason == "rl_reload")
    layer = _make_kda_layer(
        local_num_heads=2,
        head_dim=4,
        hidden_size=16,
        bias=(reason == "has_bias"),
        custom_op=(object() if reason == "has_custom_op" else None),
    )
    if reason == "quantized":
        layer.in_proj_qkvbfg_a.quant_method = object()
    orig_shape = layer.in_proj_qkvbfg_a.weight.shape

    layer._pad_in_proj_weight_for_cube()

    assert layer.in_proj_qkvbfg_a.weight.shape == orig_shape
