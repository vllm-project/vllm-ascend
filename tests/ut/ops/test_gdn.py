#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)

from vllm_ascend.attention import gdn as gdn_module
from vllm_ascend.attention.gdn import (
    _PACKED_CONV_WEIGHT_NAME,
    _get_base_conv1d,
    _get_packed_conv_weights,
    _split_head_first_conv_output,
    gdn_supports_shared_mxfp8_input,
    initialize_packed_conv_weight,
)
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


class _RecordingQuantMethod(QuantizeMethodBase):
    def __init__(self, events: list[str] | None = None):
        self.events = events if events is not None else []

    def create_weights(self, layer, *args, **kwargs):
        return None

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer):
        self.events.append("process")


def _make_layer(weight: torch.Tensor, *, lora: bool = False, events=None) -> nn.Module:
    layer = nn.Module()
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    base_conv = nn.Module()
    base_conv.weight = nn.Parameter(weight)
    base_conv.quant_method = _RecordingQuantMethod(events)
    if lora:
        layer.conv1d = nn.Module()
        layer.conv1d.base_layer = base_conv
    else:
        layer.conv1d = base_conv
    return layer


def _source_weight() -> torch.Tensor:
    return torch.arange(18 * 4, dtype=torch.float32).reshape(18, 1, 4)


def test_packed_weight_is_registered_on_base_conv():
    layer = _make_layer(_source_weight())

    initialize_packed_conv_weight(layer)

    base_conv = _get_base_conv1d(layer)
    packed = base_conv.get_parameter(_PACKED_CONV_WEIGHT_NAME)
    assert isinstance(packed, nn.Parameter)
    assert not packed.requires_grad
    assert packed.shape == (4, 18)
    assert packed.dtype == torch.bfloat16
    assert packed.device == base_conv.weight.device
    assert packed.is_contiguous()
    assert _PACKED_CONV_WEIGHT_NAME not in layer._parameters


def test_updated_packed_value_keeps_data_ptr():
    events: list[str] = []
    layer = _make_layer(_source_weight(), events=events)
    initialize_packed_conv_weight(layer)
    base_conv = _get_base_conv1d(layer)

    base_conv.quant_method.process_weights_after_loading(base_conv)
    packed = base_conv.get_parameter(_PACKED_CONV_WEIGHT_NAME)
    packed_ptr = packed.data_ptr()
    expected = base_conv.weight.squeeze(1).transpose(0, 1).to(packed.dtype)
    torch.testing.assert_close(packed, expected)

    with torch.no_grad():
        base_conv.weight.fill_(7.0)
    base_conv.quant_method.process_weights_after_loading(base_conv)

    assert packed.data_ptr() == packed_ptr
    torch.testing.assert_close(
        packed,
        base_conv.weight.squeeze(1).transpose(0, 1).to(packed.dtype),
    )
    assert events == ["process", "process"]


def test_packed_getter_resolves_lora_base_layer():
    layer = _make_layer(_source_weight(), lora=True)
    initialize_packed_conv_weight(layer)

    packed = _get_packed_conv_weights(layer)
    assert packed is layer.conv1d.base_layer.get_parameter(_PACKED_CONV_WEIGHT_NAME)
    assert _PACKED_CONV_WEIGHT_NAME not in layer.conv1d._parameters


def test_meta_weight_keeps_meta_placeholder():
    layer = _make_layer(torch.empty(18, 1, 4, device="meta"))
    initialize_packed_conv_weight(layer)

    packed = _get_packed_conv_weights(layer)
    assert packed.is_meta
    assert packed.shape == (4, 18)
    assert packed.data_ptr() == 0


def test_layerwise_reload_repacks_updated_source_in_place():
    layer = _make_layer(_source_weight())
    layer.use_dense_decode = True
    model = nn.Sequential(layer)
    initialize_packed_conv_weight(layer)
    base_conv = _get_base_conv1d(layer)
    base_conv.quant_method.process_weights_after_loading(base_conv)
    source_ptr = base_conv.weight.data_ptr()
    packed_ptr = base_conv.get_parameter(_PACKED_CONV_WEIGHT_NAME).data_ptr()

    loaded = torch.full_like(base_conv.weight, 11.0)
    layer._gdn_shared_mxfp8_input_scale_alg = 0
    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model)
    base_conv.weight.weight_loader(base_conv.weight, loaded)
    finalize_layerwise_reload(model, model_config=None)

    assert not hasattr(layer, "_gdn_shared_mxfp8_input_scale_alg")
    assert base_conv.weight.data_ptr() == source_ptr
    assert base_conv.get_parameter(_PACKED_CONV_WEIGHT_NAME).data_ptr() == packed_ptr
    torch.testing.assert_close(base_conv.weight, loaded)
    torch.testing.assert_close(
        base_conv.get_parameter(_PACKED_CONV_WEIGHT_NAME),
        loaded.squeeze(1).transpose(0, 1).to(torch.bfloat16),
    )


def test_head_first_conv_split_preserves_values_and_token_axis():
    # Unequal K/V head counts catch head/token swaps; cover TP1 and TP2.
    for tp_size in (1, 2):
        nk, nv, tokens, dim = 4 // tp_size, 8 // tp_size, 7, 16
        flat = torch.arange(tokens * (2 * nk + nv) * dim).reshape(tokens, -1)
        head_first = flat.reshape(tokens, 2 * nk + nv, dim).transpose(0, 1).contiguous()
        actual = _split_head_first_conv_output(head_first, nk, nv)
        expected = flat.reshape(1, tokens, 2 * nk + nv, dim).split((nk, nk, nv), dim=2)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference)
            assert result.untyped_storage().data_ptr() == head_first.untyped_storage().data_ptr()
            # The public view keeps tokens on the sequence axis.
            torch.testing.assert_close(result[:, 2:], reference[:, 2:])


def _make_proj(*, group_size=32, scale_alg=0, tp_padding=(0, 0), key=kMxfp8Dynamic):
    scheme = SimpleNamespace(group_size=group_size, dynamic_mx_quant_scale_alg=scale_alg, input_quant_key=lambda: key)
    return SimpleNamespace(
        _input_quant_key=key,
        input_is_parallel=True,
        custom_op=None,
        requires_unquantized_input=False,
        mxfp8_tp_padding=tp_padding,
        quant_method=SimpleNamespace(quant_method=scheme),
    )


def _make_gdn(*, ba=None, pcp=None, **proj_kwargs):
    return SimpleNamespace(
        use_dense_decode=True,
        in_proj_qkvz=_make_proj(**proj_kwargs),
        in_proj_ba=ba or _make_proj(),
        out_proj=SimpleNamespace(pcp_group=pcp),
    )


def test_gdn_shared_mxfp8_input_support_guards():
    other = _make_gdn()
    other.use_dense_decode = False
    custom = _make_gdn()
    custom.in_proj_qkvz.custom_op = object()
    split = SimpleNamespace(
        use_dense_decode=True,
        in_proj_qkv=_make_proj(),
        in_proj_ba=_make_proj(),
        in_proj_z=_make_proj(),
        out_proj=SimpleNamespace(pcp_group=None),
    )
    missing = SimpleNamespace(in_proj_qkvz=_make_proj(), out_proj=SimpleNamespace(pcp_group=None))
    op = SimpleNamespace(npu_dynamic_mx_quant=lambda *args, **kwargs: None)
    cases = (
        (_make_gdn(), op, True),
        (split, op, True),
        (other, op, False),
        (missing, op, False),
        (custom, op, False),
        (_make_gdn(tp_padding=(0, 16)), op, False),
        (_make_gdn(group_size=64), op, False),
        (_make_gdn(pcp=object()), op, False),
        (_make_gdn(), SimpleNamespace(), False),
    )
    a5, a2 = get_hardware_profile(AscendDeviceType.A5), get_hardware_profile(AscendDeviceType.A2)
    with patch.object(gdn_module, "get_current_hardware_profile", return_value=a5):
        for layer, tnpu, expected in cases:
            with patch.object(gdn_module, "torch_npu", tnpu):
                assert gdn_supports_shared_mxfp8_input(layer) is expected
    with patch.object(gdn_module, "get_current_hardware_profile", return_value=a2):
        assert not gdn_supports_shared_mxfp8_input(_make_gdn())


def test_gdn_shared_input_quantization_and_cache_lifecycle():
    x = torch.randn(3, 64, dtype=torch.bfloat16)
    data = torch.zeros_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.ones(3, 2)
    a5, a2 = get_hardware_profile(AscendDeviceType.A5), get_hardware_profile(AscendDeviceType.A2)
    with patch.object(gdn_module, "get_current_hardware_profile", return_value=a2):
        assert gdn_module._maybe_quantize_gdn_input(_make_gdn(), x) is x
    with (
        patch.object(gdn_module, "get_current_hardware_profile", return_value=a5),
        patch.object(gdn_module.torch_npu, "npu_dynamic_mx_quant", create=True, return_value=(data, scale)) as quant,
    ):
        layer = _make_gdn()
        for unsupported in (x.t().contiguous().t(), x.float(), x[:, :31].contiguous()):
            assert gdn_module._maybe_quantize_gdn_input(layer, unsupported) is unsupported
        quant.assert_not_called()
        qa = gdn_module._maybe_quantize_gdn_input(layer, x)
        assert isinstance(qa, gdn_module.QuantizedActivation)
        assert (qa.data, qa.scale, qa.orig_shape, qa.orig_dtype, qa.quant_key) == (
            data,
            scale,
            x.shape,
            x.dtype,
            kMxfp8Dynamic,
        )
        quant.assert_called_once_with(
            x, axis=-1, round_mode="rint", dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=0
        )
        gdn_module.initialize_gdn_shared_input(layer)
        layer.process_weights_after_loading()
        assert layer._gdn_shared_mxfp8_input_scale_alg == 0 and gdn_supports_shared_mxfp8_input(layer)
        layer.in_proj_qkvz.quant_method.quant_method.group_size = 64
        assert gdn_supports_shared_mxfp8_input(layer)
        gdn_module._invalidate_gdn_shared_input(layer)
        assert not gdn_supports_shared_mxfp8_input(layer)
        layer.in_proj_qkvz.quant_method.quant_method.group_size = 32
        layer._ascend_refresh_after_weight_update()
        assert layer._gdn_shared_mxfp8_input_scale_alg == 0 and gdn_supports_shared_mxfp8_input(layer)
