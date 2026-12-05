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

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)

from vllm_ascend.attention import gdn
from vllm_ascend.attention.gdn import (
    _PACKED_CONV_WEIGHT_NAME,
    _get_base_conv1d,
    _get_packed_conv_weights,
    _split_head_first_conv_output,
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
    model = nn.Sequential(layer)
    initialize_packed_conv_weight(layer)
    base_conv = _get_base_conv1d(layer)
    base_conv.quant_method.process_weights_after_loading(base_conv)
    source_ptr = base_conv.weight.data_ptr()
    packed_ptr = base_conv.get_parameter(_PACKED_CONV_WEIGHT_NAME).data_ptr()

    loaded = torch.full_like(base_conv.weight, 11.0)
    record_metadata_for_reloading(model)
    initialize_layerwise_reload(model)
    base_conv.weight.weight_loader(base_conv.weight, loaded)
    finalize_layerwise_reload(model, model_config=None)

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


@pytest.mark.parametrize(
    ("token_count", "use_packed", "use_fused_prepare"),
    [
        (0, True, False),
        (1, True, False),
        (300, True, True),
        ((2, 8192), True, True),
        ((1, 8192), True, False),
        ((1, sys.maxsize), False, False),
    ],
    ids=["empty", "one-token", "concrete", "bounded-multiple-rows", "bounded-symbol", "unbounded-symbol"],
)
def test_gdn_forward_packed_z_symbolic_token_count(monkeypatch, token_count, use_packed, use_fused_prepare):
    head_size = 128
    num_value_heads = 2
    key_dim = head_size
    value_dim = num_value_heads * head_size
    packed_width = 2 * key_dim + 2 * value_dim
    shape_env = ShapeEnv()
    tokens = token_count
    if isinstance(token_count, tuple):
        tokens = shape_env.create_unbacked_symint()
        shape_env.constrain_symbol_range(tokens.node.expr, *token_count)

    packed_norm = Mock(side_effect=lambda x, *_: x.flatten(1))
    fused_prepare = Mock(wraps=gdn.fused_gdn_prepare)
    monkeypatch.setattr(gdn, "gdn_rms_norm_packed_z", packed_norm)
    monkeypatch.setattr(gdn, "fused_gdn_prepare", fused_prepare)
    monkeypatch.setattr(gdn, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", lambda *args: None, raising=False)

    with FakeTensorMode(shape_env=shape_env):
        hidden_states = torch.empty((tokens, packed_width), dtype=torch.bfloat16)
        norm = Mock(side_effect=lambda x, z: x)
        norm.weight = torch.ones(head_size, dtype=hidden_states.dtype)
        norm.bias = None
        norm.eps = 1e-6
        norm.norm_before_gate = True
        norm.group_size = None
        norm.activation = "silu"
        layer = SimpleNamespace(
            in_proj_qkvz=lambda x: (x, None),
            in_proj_ba=lambda x: (x[:, : 2 * num_value_heads], None),
            _split_ba_for_tp=lambda x: x.split(num_value_heads, dim=-1),
            gqa_interleaved_layout=False,
            key_dim=key_dim,
            value_dim=value_dim,
            tp_size=1,
            head_v_dim=head_size,
            num_v_heads=num_value_heads,
            norm=norm,
            prefix="gdn",
            out_proj=lambda x: (x, None),
        )

        output = gdn.AscendGatedDeltaNetAttention.forward(layer, hidden_states)

    assert fused_prepare.call_count == int(use_fused_prepare)
    assert packed_norm.call_count == int(use_packed)
    assert norm.call_count == int(not use_packed)
    assert output.shape == (tokens, value_dim)
