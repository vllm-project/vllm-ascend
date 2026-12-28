# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""Tests for online quantization of Ascend draft LM heads."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.config.quantization import QuantizationConfigArgs, QuantSpec
from vllm.model_executor.layers.quantization import _CUSTOMIZED_METHOD_TO_QUANT_CONFIG, get_quantization_config
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.platforms import current_platform

import vllm_ascend
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead, VocabParallelMode, VocabParallelPlan
from vllm_ascend.quantization.draft_lm_head import AscendOnlineQuantizationConfig
from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod
from vllm_ascend.quantization.methods.registry import get_scheme_class
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLmHeadMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import (
    AscendW8A8MXFP8DynamicLmHeadMethod,
)


def spec_runtime():
    return SimpleNamespace(use_v2_model_runner=True, quant_config=None, additional_config={})


@pytest.fixture
def a5_profile():
    with (
        patch(
            "vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(AscendDeviceType.A5)
        ),
        patch(
            "vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8.get_current_vllm_config",
            return_value=spec_runtime(),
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


def test_quantization_plugin_skips_online_import_on_cpu(monkeypatch):
    monkeypatch.setattr(current_platform, "device_type", "cpu")
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.quantization.online.base", None)
    vllm_ascend.register_quantization()


@requires_draft_config
def test_npu_plugin_registers_draft_config():
    from vllm.model_executor.layers.quantization.online.lm_head import lm_head_quant_config

    with (
        patch.dict(_CUSTOMIZED_METHOD_TO_QUANT_CONFIG),
        patch.object(current_platform, "device_type", "npu"),
    ):
        _CUSTOMIZED_METHOD_TO_QUANT_CONFIG.pop("online", None)
        vllm_ascend.register_quantization()
        assert get_quantization_config("online") is AscendOnlineQuantizationConfig
        spec = QuantizationConfigArgs(draft_lm_head="int8").draft_lm_head
        method = lm_head_quant_config(spec).get_quant_method(torch.nn.Module(), "lm_head")
        assert isinstance(method.quant_method, AscendW8A8DynamicLmHeadMethod)


@requires_draft_config
@pytest.mark.parametrize(
    "device,weight,name,available",
    [
        (AscendDeviceType.A5, "fp8_per_channel_static", "fp8", "['int8', 'mxfp8']"),
        (AscendDeviceType.A2, "nvfp4", "nvfp4", "['int8']"),
    ],
)
def test_unsupported_format_lists_available_formats(device, weight, name, available):
    with (
        patch("vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(device)),
        pytest.raises(ValueError) as exc,
    ):
        _method(QuantSpec(weight=weight))
    assert str(exc.value) == (
        f"Unsupported draft_lm_head_quantization {name!r}; supported formats on this platform: {available}"
    )


@requires_draft_config
def test_mxfp8_requires_mx_matmul():
    with (
        patch(
            "vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(AscendDeviceType.A2)
        ),
        pytest.raises(NotImplementedError, match="MXFP8"),
    ):
        _method(QuantSpec(weight="mxfp8"))


@requires_draft_config
@pytest.mark.parametrize("override", [{"activation": None}, {"activation": "fp8_per_token"}, {"hadamard_size": 32}])
def test_draft_head_rejects_unsupported_recipe(override, a5_profile):
    with pytest.raises(ValueError, match="Unsupported Ascend draft LM head recipe"):
        _method(QuantSpec(weight="mxfp8", **override))


@requires_draft_config
def test_mxfp8_factory_builds_lm_head_method(a5_profile):
    method = _method(QuantSpec(weight="mxfp8", activation="mxfp8"))
    assert type(method) is AscendEmbeddingMethod
    assert type(method.quant_method) is AscendW8A8MXFP8DynamicLmHeadMethod
    # Online copies carry no quant description; the MX group size is fixed.
    assert method.quant_method.group_size == 32


@requires_draft_config
@pytest.mark.parametrize("device", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
def test_int8_factory_builds_lm_head_method(device):
    with patch("vllm_ascend.device.hardware_profile._CURRENT_HARDWARE_PROFILE", get_hardware_profile(device)):
        method = _method(QuantSpec(weight="int8_per_channel_static"))
    assert type(method) is AscendEmbeddingMethod
    assert type(method.quant_method) is AscendW8A8DynamicLmHeadMethod


@pytest.mark.parametrize(
    "quant_type,layer_type",
    [("W8A8_DYNAMIC", "lm_head"), ("W8A8_MXFP8", "lm_head")],
)
def test_lm_head_schemes_are_not_registered(quant_type, layer_type):
    """The online LmHead schemes are factory-owned, not checkpoint formats:
    registering them would change ModelSlim dispatch for W8A8 checkpoints."""
    assert get_scheme_class(quant_type, layer_type) is None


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


def test_online_mxfp8_copy_packs_and_pads_scales(a5_profile):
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
        AscendW8A8MXFP8DynamicLmHeadMethod().process_weights_after_loading(head)

    expected = torch.tensor([[[1, 2], [4, 5]], [[3, 0], [6, 0]]], dtype=torch.uint8)
    torch.testing.assert_close(head.weight_scale, expected)
    assert head.weight_scale.device == head.weight.device
    assert head.weight.dtype == torch.float8_e4m3fn
    torch.testing.assert_close(head.weight.float(), weight.to(torch.float8_e4m3fn).float().T)
    torch.testing.assert_close(original_scale, torch.full_like(original_scale, 7))


@requires_draft_config
def test_draft_config_builds_fresh_methods():
    spec = QuantSpec(weight="int8_per_channel_static")
    config = AscendOnlineQuantizationConfig.for_draft_lm_head(spec)
    # Single-rank standard sharding: the full vocabulary lives on this rank.
    plan = VocabParallelPlan(VocabParallelMode.STANDARD, 0, 1)

    with (
        patch("vllm_ascend.ops.vocab_parallel_embedding._resolve_vocab_parallel_plan", return_value=plan),
        patch("vllm_ascend.ops.vocab_parallel_embedding.get_current_vllm_config", return_value=spec_runtime()),
    ):
        head = AscendParallelLMHead(
            32,
            8,
            params_dtype=torch.float16,
            org_num_embeddings=32,
            quant_config=config,
            prefix="lm_head",
        )
        fresh = config.get_quant_method(head, "lm_head")
    assert isinstance(head.quant_method, AscendEmbeddingMethod)
    assert isinstance(fresh.quant_method, AscendW8A8DynamicLmHeadMethod)
    assert head.quant_method.quant_method is not fresh.quant_method
    assert head.prefix == "lm_head"
    assert head.input_size == 8
    assert head.input_size_per_partition == 8
    assert head.output_size_per_partition == head.num_embeddings_per_partition
    assert head.output_partition_sizes == [head.output_size_per_partition]
