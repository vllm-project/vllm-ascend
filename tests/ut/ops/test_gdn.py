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

import torch
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)

from vllm_ascend.attention.gdn import (
    _FUSED_IN_PROJ_MAX_TOKENS,
    _PACKED_CONV_WEIGHT_NAME,
    _get_base_conv1d,
    _get_packed_conv_weights,
    _refresh_fused_in_proj_qkvz_ba,
    _split_head_first_conv_output,
    initialize_packed_conv_weight,
    refresh_recurrent_gate_biases,
)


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


def _make_packed_gdn_proj_layer(
    *,
    qkvz_n: int = 32,
    ba_n: int = 6,
    hidden: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    shared_qm: bool = False,
) -> nn.Module:
    layer = _make_layer(_source_weight())
    layer.gqa_interleaved_layout = False
    layer.use_packed_gdn = True
    layer.dt_bias = nn.Parameter(torch.zeros(4, dtype=dtype), requires_grad=False)
    qm_shared = UnquantizedLinearMethod() if shared_qm else None
    for attr, out_dim in (("in_proj_qkvz", qkvz_n), ("in_proj_ba", ba_n)):
        proj = nn.Module()
        proj.weight = nn.Parameter(torch.randn(out_dim, hidden, dtype=dtype), requires_grad=False)
        proj.bias = None
        proj.quant_method = qm_shared if shared_qm else UnquantizedLinearMethod()
        setattr(layer, attr, proj)
    return layer


def test_fused_in_proj_qkvz_ba_pads_matches_and_preserves_data_ptr():
    # qkvz_n=32, ba_n=6 -> 38 rows -> padded to 48 cols in transposed [K, N_pad] weight.
    layer = _make_packed_gdn_proj_layer(qkvz_n=32, ba_n=6, hidden=16, shared_qm=True)
    initialize_packed_conv_weight(layer)

    layer.in_proj_qkvz.quant_method.process_weights_after_loading(layer.in_proj_qkvz)
    layer.in_proj_ba.quant_method.process_weights_after_loading(layer.in_proj_ba)

    w_t = layer._fused_in_proj_qkvz_ba_weight_t
    assert w_t is not None
    assert w_t.shape == (16, 48)
    assert layer._fused_in_proj_qkvz_n == 32
    assert layer._fused_in_proj_ba_n == 6
    ptr_before = w_t.data_ptr()

    x = torch.randn(4, 16, dtype=torch.bfloat16)
    fused = torch.matmul(x, w_t)
    qkvz = fused[:, : layer._fused_in_proj_qkvz_n]
    ba = fused[:, layer._fused_in_proj_qkvz_n : layer._fused_in_proj_qkvz_n + layer._fused_in_proj_ba_n]
    torch.testing.assert_close(qkvz, torch.nn.functional.linear(x, layer.in_proj_qkvz.weight))
    torch.testing.assert_close(ba, torch.nn.functional.linear(x, layer.in_proj_ba.weight))

    # Reload via refresh_recurrent_gate_biases must update values in-place (ACLGraph safe).
    with torch.no_grad():
        layer.in_proj_ba.weight.fill_(0.25)
    refresh_recurrent_gate_biases(nn.Sequential(layer))
    assert layer._fused_in_proj_qkvz_ba_weight_t.data_ptr() == ptr_before
    fused_after = torch.matmul(x, layer._fused_in_proj_qkvz_ba_weight_t)
    ba_after = fused_after[:, 32:38]
    torch.testing.assert_close(ba_after, torch.nn.functional.linear(x, layer.in_proj_ba.weight))
    assert _FUSED_IN_PROJ_MAX_TOKENS == 128


def test_fused_in_proj_qkvz_ba_respects_safety_guards():
    # Quantized, biased, LoRA-wrapped, interleaved, and meta weights must not fuse.
    for mutator in (
        lambda m: setattr(m, "gqa_interleaved_layout", True),
        lambda m: setattr(m, "use_packed_gdn", False),
        lambda m: setattr(m.in_proj_ba, "bias", nn.Parameter(torch.zeros(6, dtype=torch.bfloat16))),
        lambda m: setattr(m.in_proj_qkvz, "base_layer", nn.Module()),
        lambda m: setattr(m.in_proj_qkvz, "quant_method", _RecordingQuantMethod()),
        lambda m: setattr(m.in_proj_ba, "weight_scale", torch.ones(6)),
        lambda m: setattr(
            m.in_proj_ba, "weight", nn.Parameter(torch.empty(6, 16, dtype=torch.bfloat16, device="meta"))
        ),
    ):
        layer = _make_packed_gdn_proj_layer()
        mutator(layer)
        assert not _refresh_fused_in_proj_qkvz_ba(layer)
        assert layer._fused_in_proj_qkvz_ba_weight_t is None
