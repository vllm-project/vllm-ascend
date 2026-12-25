# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for AscendOnlineQuantizationConfig and AscendOnlineW8A16LinearMethod."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8DynamicTokenSym,
    kInt8StaticChannelSym,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.configs.online_config import (
    AscendOnlineQuantizationConfig,
    AscendOnlineW8A16LinearMethod,
    quantize_int8_per_channel_sym,
)


def _make_vllm_config_patch(dtype: torch.dtype = torch.bfloat16):
    cfg = SimpleNamespace(model_config=SimpleNamespace(dtype=dtype))
    return patch(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        return_value=cfg,
    )


class _DummyLinear(LinearBase):
    def __init__(self):
        torch.nn.Module.__init__(self)


class _DummyEmbedding(VocabParallelEmbedding):
    def __init__(self):
        torch.nn.Module.__init__(self)


class _DummyLMHead(ParallelLMHead):
    def __init__(self):
        torch.nn.Module.__init__(self)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_quantize_int8_per_channel_sym_accuracy(dtype):
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=dtype)
    codes, scales = quantize_int8_per_channel_sym(w)

    assert codes.dtype == torch.int8
    assert codes.shape == (64, 128)
    assert scales.dtype == dtype
    assert scales.shape == (64,)

    reconstructed = codes.float() * scales.float().unsqueeze(-1)
    cos_sim = torch.nn.functional.cosine_similarity(w.float().flatten(), reconstructed.flatten(), dim=0)
    assert cos_sim.item() > 0.9999


def test_quantize_int8_per_channel_sym_zero_rows():
    w = torch.zeros(8, 32, dtype=torch.bfloat16)
    w[0] = torch.linspace(-1.0, 1.0, 32, dtype=torch.bfloat16)
    codes, scales = quantize_int8_per_channel_sym(w)

    assert torch.isfinite(scales.float()).all()
    assert torch.all(scales > 0)
    assert torch.all(codes[1:] == 0)


def test_online_config_dispatches_w8a16_and_unquantized_fallbacks():
    args = QuantizationConfigArgs(
        linear=QuantSpec(weight=kInt8StaticChannelSym, activation=None),
        ignore=["vision_encoder.*"],
    )
    cfg = AscendOnlineQuantizationConfig(args)

    linear_layer = _DummyLinear()
    ignored_layer = _DummyLinear()
    embed_layer = _DummyEmbedding()
    lm_head_layer = _DummyLMHead()

    with _make_vllm_config_patch():
        q_method = cfg.get_quant_method(linear_layer, prefix="model.layers.0.mlp.down_proj")
        ignored_method = cfg.get_quant_method(ignored_layer, prefix="vision_encoder.fc1")
        embed_method = cfg.get_quant_method(embed_layer, prefix="model.embed_tokens")
        lm_head_method = cfg.get_quant_method(lm_head_layer, prefix="lm_head")

    assert isinstance(q_method, AscendOnlineW8A16LinearMethod)
    assert isinstance(ignored_method, AscendUnquantizedLinearMethod)
    assert isinstance(embed_method, UnquantizedEmbeddingMethod)
    assert isinstance(lm_head_method, UnquantizedEmbeddingMethod)


@pytest.mark.skipif(
    "lm_head" not in getattr(QuantizationConfigArgs, "__dataclass_fields__", {}),
    reason="QuantizationConfigArgs.lm_head requires vLLM main",
)
def test_online_config_dispatches_lm_head_when_requested():
    args = QuantizationConfigArgs(
        lm_head=QuantSpec(weight=kInt8StaticChannelSym, activation=None),
    )
    cfg = AscendOnlineQuantizationConfig(args)
    lm_head_layer = _DummyLMHead()

    with _make_vllm_config_patch():
        method = cfg.get_quant_method(lm_head_layer, prefix="lm_head")

    assert isinstance(method, AscendOnlineW8A16LinearMethod)


def test_online_config_rejects_hadamard_size():
    args = QuantizationConfigArgs(
        linear=QuantSpec(weight=kInt8StaticChannelSym, activation=None, hadamard_size=64),
    )
    cfg = AscendOnlineQuantizationConfig(args)

    with pytest.raises(NotImplementedError, match="hadamard_size"):
        cfg.get_quant_method(_DummyLinear(), prefix="model.layers.0.mlp.down_proj")


def test_online_config_rejects_omitted_or_non_null_activation():
    # Omitting `activation` is reserved for future dynamic W8A8 (#22970) and
    # must not silently resolve to W8A16.
    omitted_cfg = AscendOnlineQuantizationConfig(QuantizationConfigArgs(linear=QuantSpec(weight=kInt8StaticChannelSym)))
    with pytest.raises(NotImplementedError, match="activation"):
        omitted_cfg.get_quant_method(_DummyLinear(), prefix="model.layers.0.mlp.down_proj")

    non_null_cfg = AscendOnlineQuantizationConfig(
        QuantizationConfigArgs(linear=QuantSpec(weight=kInt8StaticChannelSym, activation=kFp8DynamicTokenSym))
    )
    with pytest.raises(NotImplementedError, match="activation"):
        non_null_cfg.get_quant_method(_DummyLinear(), prefix="model.layers.0.mlp.down_proj")


def test_online_w8a16_rejects_non_null_or_implicit_activation():
    with pytest.raises(NotImplementedError, match="weight-only"):
        AscendOnlineW8A16LinearMethod.resolve_activation_quant_key(kFp8DynamicTokenSym, explicit=True)
    with pytest.raises(NotImplementedError, match="weight-only"):
        AscendOnlineW8A16LinearMethod.resolve_activation_quant_key(None, explicit=False)


def test_online_w8a16_process_weights_and_apply():
    layer = torch.nn.Module()
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.randn(32, 64, dtype=torch.bfloat16), requires_grad=False),
    )
    with _make_vllm_config_patch():
        method = AscendOnlineW8A16LinearMethod()

    with patch(
        "vllm_ascend.quantization.configs.online_config.maybe_trans_nz",
        side_effect=lambda t: t,
    ) as mock_nz:
        method.process_weights_after_loading(layer)
        # Second call must be a no-op.
        method.process_weights_after_loading(layer)

    mock_nz.assert_called_once()
    assert layer.weight.dtype == torch.int8
    assert layer.weight.shape == (64, 32)
    assert layer.weight_scale.shape == (32,)
    assert layer.weight_scale.dtype == torch.bfloat16
    assert layer.weight_offset.shape == (32,)
    assert torch.all(layer.weight_offset == 0)

    x = torch.randn(4, 64, dtype=torch.bfloat16)
    expected = torch.randn(4, 32, dtype=torch.bfloat16)
    with patch(
        "vllm_ascend.quantization.configs.online_config.torch_npu.npu_weight_quant_batchmatmul",
        return_value=expected,
        create=True,
    ) as mock_mm:
        out = method.apply(layer, x)

    assert out is expected
    mock_mm.assert_called_once_with(
        x=x,
        weight=layer.weight,
        antiquant_scale=layer.weight_scale,
        antiquant_offset=layer.weight_offset,
        bias=None,
    )


def test_online_w8a16_respects_skip_weight_nz_conversion():
    layer = torch.nn.Module()
    layer.skip_weight_nz_conversion = True
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.randn(16, 32, dtype=torch.bfloat16), requires_grad=False),
    )
    with _make_vllm_config_patch():
        method = AscendOnlineW8A16LinearMethod()

    with patch("vllm_ascend.quantization.configs.online_config.maybe_trans_nz") as mock_nz:
        method.process_weights_after_loading(layer)

    mock_nz.assert_not_called()
    assert layer.weight.dtype == torch.int8
    assert layer.weight.shape == (32, 16)
