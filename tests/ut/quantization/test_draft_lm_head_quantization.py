# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Tests for online quantization of Ascend draft LM heads."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.configs.online_config import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod
from vllm_ascend.quantization.methods.online.int8 import AscendInt8PerChannelOnlineLinearMethod
from vllm_ascend.quantization.methods.registry import get_scheme_class
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLmHeadMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicLmHeadMethod,
)


@pytest.fixture
def hardware_profile(request):
    device = getattr(request, "param", AscendDeviceType.A5)
    with (
        patch("vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(device)),
        patch(
            "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
            return_value=SimpleNamespace(quant_config=SimpleNamespace(quant_description={"group_size": 128})),
        ),
        patch(
            "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_dynamic_mx_quant_scale_alg",
            return_value=1,
        ),
    ):
        yield


def _method(spec):
    config = AscendOnlineQuantizationConfig.for_draft_lm_head(spec)
    return config.get_quant_method(torch.nn.Module(), "lm_head")


requires_draft_config = pytest.mark.skipif(
    not hasattr(OnlineQuantizationConfig, "for_draft_lm_head"), reason="Requires vLLM #67908"
)


@requires_draft_config
def test_online_linear_and_draft_head_share_registration(hardware_profile):
    from vllm.model_executor.layers.quantization.online.lm_head import lm_head_quant_config

    args = QuantizationConfigArgs(linear="int8_per_channel_static", draft_lm_head="mxfp8")
    target = get_quantization_config("online")(args)
    draft = lm_head_quant_config(args.draft_lm_head)

    assert target.resolve_quant_method_cls(LinearBase, "model.proj")[-1] is AscendInt8PerChannelOnlineLinearMethod
    assert target.resolve_quant_method_cls(ParallelLMHead, "lm_head") is None
    assert isinstance(
        draft.get_quant_method(torch.nn.Module(), "lm_head").quant_method, AscendW8A8MXFP8DynamicLmHeadMethod
    )


@requires_draft_config
@pytest.mark.parametrize(
    "hardware_profile,fmt,scheme",
    [
        (AscendDeviceType.A2, "int8", AscendW8A8DynamicLmHeadMethod),
        (AscendDeviceType.A3, "int8", AscendW8A8DynamicLmHeadMethod),
        (AscendDeviceType.A5, "int8", AscendW8A8DynamicLmHeadMethod),
        (AscendDeviceType.A5, "mxfp8", AscendW8A8MXFP8DynamicLmHeadMethod),
    ],
    indirect=["hardware_profile"],
)
def test_online_config_builds_fresh_draft_methods(hardware_profile, fmt, scheme):
    from vllm.model_executor.layers.quantization.online.lm_head import lm_head_quant_config

    assert get_quantization_config("online") is AscendOnlineQuantizationConfig
    config = lm_head_quant_config(QuantizationConfigArgs(draft_lm_head=fmt).draft_lm_head)
    layer = torch.nn.Module()
    method = config.get_quant_method(layer, "lm_head")
    assert type(method) is AscendEmbeddingMethod
    assert type(method.quant_method) is scheme
    assert method.quant_method is not config.get_quant_method(layer, "lm_head").quant_method


@requires_draft_config
@pytest.mark.parametrize(
    "hardware_profile,weight,available",
    [
        (AscendDeviceType.A5, "fp8_per_channel_static", "['int8', 'mxfp8']"),
        (AscendDeviceType.A2, "nvfp4", "['int8']"),
    ],
    indirect=["hardware_profile"],
)
def test_unsupported_format_lists_available_formats(hardware_profile, weight, available):
    with pytest.raises(ValueError) as exc:
        _method(QuantSpec(weight=weight))
    assert str(exc.value) == (
        f"Unsupported draft_lm_head_quantization {weight!r}; supported formats on this platform: {available}"
    )


@requires_draft_config
@pytest.mark.parametrize("hardware_profile", [AscendDeviceType.A2], indirect=True)
def test_mxfp8_requires_mx_matmul(hardware_profile):
    with pytest.raises(NotImplementedError, match="MXFP8"):
        _method(QuantSpec(weight="mxfp8"))


@requires_draft_config
@pytest.mark.parametrize("override", [{"activation": None}, {"activation": "fp8_per_token"}, {"hadamard_size": 32}])
def test_draft_head_rejects_unsupported_recipe(override, hardware_profile):
    with pytest.raises(ValueError, match="Unsupported Ascend draft LM head recipe"):
        _method(QuantSpec(weight="mxfp8", **override))


def test_draft_schemes_do_not_override_modelslim():
    assert get_scheme_class("W8A8_DYNAMIC", "lm_head") is None
    assert get_scheme_class("W8A8_MXFP8", "lm_head") is None


def test_online_int8_copy_converts_per_channel_weights():
    head = torch.nn.Module()
    weight = torch.arange(12, dtype=torch.float16).reshape(3, 4)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    head.weight_scale = torch.nn.Parameter(torch.empty(3, 1), requires_grad=False)
    head.weight_offset = torch.nn.Parameter(torch.ones(3, 1), requires_grad=False)
    scales = torch.tensor([0.25, 0.5, 1.0])
    quantized = weight.to(torch.int8) - 6

    def quantize(chunk, dst_type):
        assert dst_type == torch.int8
        torch.testing.assert_close(chunk, weight)
        return quantized, scales

    with (
        patch("torch_npu.npu_dynamic_quant", side_effect=quantize),
        patch("vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.maybe_trans_nz", side_effect=lambda x: x),
    ):
        AscendW8A8DynamicLmHeadMethod().process_weights_after_loading(head)

    torch.testing.assert_close(head.weight, quantized.T)
    torch.testing.assert_close(head.weight_scale, scales)
    torch.testing.assert_close(head.weight_offset, torch.zeros(3))


def test_online_mxfp8_copy_packs_and_pads_scales(hardware_profile):
    head = torch.nn.Module()
    # Three groups per row. The operator returns a fourth, unused scale.
    weight = torch.arange(192, dtype=torch.float16).reshape(2, 96)
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    original_scale = torch.full((2, 3), 7, dtype=torch.uint8)
    head.weight_scale = torch.nn.Parameter(original_scale, requires_grad=False)
    head.skip_weight_nz_conversion = True
    scales = torch.tensor([[[1, 2], [3, 99]], [[4, 5], [6, 99]]], dtype=torch.uint8)

    def quantize(chunk, dst_type, block_size, scale_alg):
        assert dst_type == torch.float8_e4m3fn
        assert block_size == 32
        return chunk.to(dst_type), scales

    with patch("torch_npu.npu_dynamic_mx_quant", side_effect=quantize):
        method = AscendW8A8MXFP8DynamicLmHeadMethod()
        assert method.group_size == 32
        method.process_weights_after_loading(head)

    expected = torch.tensor([[[1, 2], [4, 5]], [[3, 0], [6, 0]]], dtype=torch.uint8)
    torch.testing.assert_close(head.weight_scale, expected)
    assert head.weight_scale.device == head.weight.device
    assert head.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(head.weight.float(), weight.to(torch.float8_e4m3fn).float().T)
    torch.testing.assert_close(original_scale, torch.full_like(original_scale, 7))
