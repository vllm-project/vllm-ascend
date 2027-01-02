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
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.model_loader.reload.direct import (
    begin_direct_reload,
    record_checkpoint_layout,
)
from vllm.model_executor.offloader.base import NoopOffloader

from vllm_ascend.attention.gdn import (
    _PACKED_CONV_WEIGHT_NAME,
    _get_base_conv1d,
    _get_packed_conv_weights,
    _split_head_first_conv_output,
    fuse_gdn_input_projections,
    initialize_packed_conv_weight,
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


class _FakeUnquantizedLinearMethod:
    pass


def _make_fused_gdn_projection(weight: torch.Tensor) -> nn.Module:
    projection = nn.Module()
    projection.weight = nn.Parameter(weight.clone())
    projection.bias = None
    projection.quant_method = _FakeUnquantizedLinearMethod()
    projection.skip_weight_nz_conversion = False
    return projection


def _make_fused_gdn_model(qkvz_rows: int = 6, ba_rows: int = 2, hidden: int = 4):
    attn = nn.Module()
    attn.gqa_interleaved_layout = False
    attn.disable_tp_for_ba_proj = False
    attn.use_packed_gdn = True
    attn.in_proj_qkvz = _make_fused_gdn_projection(
        torch.arange(qkvz_rows * hidden, dtype=torch.bfloat16).reshape(qkvz_rows, hidden)
    )
    attn.in_proj_ba = _make_fused_gdn_projection(
        torch.arange(ba_rows * hidden, dtype=torch.bfloat16).reshape(ba_rows, hidden) + 100
    )
    layer = nn.Module()
    layer.linear_attn = attn
    model = nn.Module()
    model.layers = nn.ModuleList([layer])
    return model, attn


def _patch_fused_gdn_test(monkeypatch) -> None:
    monkeypatch.setattr("vllm_ascend.ops.linear.AscendUnquantizedLinearMethod", _FakeUnquantizedLinearMethod)
    monkeypatch.setattr("vllm_ascend.attention.gdn.get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr("vllm_ascend.attention.gdn.get_offloader", lambda: NoopOffloader())
    monkeypatch.delenv("VLLM_ASCEND_DISABLE_GDN_FUSED_INPROJ", raising=False)


def test_fuse_gdn_input_projections_shares_one_weight_storage(monkeypatch):
    _patch_fused_gdn_test(monkeypatch)
    model, attn = _make_fused_gdn_model()
    expected_qkvz = attn.in_proj_qkvz.weight.detach().clone()
    expected_ba = attn.in_proj_ba.weight.detach().clone()

    assert fuse_gdn_input_projections(model) == 1

    fused = attn._gdn_fused_in_proj_weight
    assert fused.shape == (8, 4)
    assert attn._gdn_fused_in_proj_split == 6
    assert attn.in_proj_qkvz.weight.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr()
    assert attn.in_proj_ba.weight.untyped_storage().data_ptr() == fused.untyped_storage().data_ptr()
    assert attn.in_proj_qkvz.weight.data_ptr() == fused.data_ptr()
    assert attn.in_proj_ba.weight.data_ptr() == fused.data_ptr() + 6 * 4 * fused.element_size()
    torch.testing.assert_close(attn.in_proj_qkvz.weight, expected_qkvz)
    torch.testing.assert_close(attn.in_proj_ba.weight, expected_ba)
    assert attn.in_proj_qkvz.skip_weight_nz_conversion
    assert attn.in_proj_ba.skip_weight_nz_conversion
    assert set(model.state_dict()) == {
        "layers.0.linear_attn.in_proj_qkvz.weight",
        "layers.0.linear_attn.in_proj_ba.weight",
    }


def test_fuse_gdn_input_projections_respects_guards(monkeypatch):
    _patch_fused_gdn_test(monkeypatch)

    def assert_skipped(mutate, *, env: str | None = None, pcp_world: int = 1):
        model, attn = _make_fused_gdn_model()
        mutate(attn)
        monkeypatch.setattr("vllm_ascend.attention.gdn.get_pcp_group", lambda: SimpleNamespace(world_size=pcp_world))
        if env is None:
            monkeypatch.delenv("VLLM_ASCEND_DISABLE_GDN_FUSED_INPROJ", raising=False)
        else:
            monkeypatch.setenv("VLLM_ASCEND_DISABLE_GDN_FUSED_INPROJ", env)
        assert fuse_gdn_input_projections(model) == 0
        assert not hasattr(attn, "_gdn_fused_in_proj_weight")

    assert_skipped(lambda attn: setattr(attn, "disable_tp_for_ba_proj", True))
    assert_skipped(lambda attn: setattr(attn, "gqa_interleaved_layout", True))
    assert_skipped(lambda attn: setattr(attn, "use_packed_gdn", False))
    assert_skipped(lambda attn: setattr(attn, "vllm_config", SimpleNamespace(lora_config=object())))
    assert_skipped(lambda attn: setattr(attn.in_proj_qkvz, "base_layer", nn.Module()))
    assert_skipped(lambda attn: setattr(attn.in_proj_ba, "bias", nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))))
    assert_skipped(lambda attn: setattr(attn.in_proj_qkvz, "quant_method", object()))
    assert_skipped(
        lambda attn: setattr(
            attn.in_proj_qkvz, "weight", nn.Parameter(attn.in_proj_qkvz.weight.detach().to(torch.float16))
        )
    )
    assert_skipped(lambda attn: None, env="1")
    assert_skipped(lambda attn: None, pcp_world=2)


def test_fuse_gdn_input_projections_skips_with_active_offloader(monkeypatch):
    _patch_fused_gdn_test(monkeypatch)
    monkeypatch.setattr("vllm_ascend.attention.gdn.get_offloader", lambda: object())
    model, attn = _make_fused_gdn_model()

    assert fuse_gdn_input_projections(model) == 0
    assert not hasattr(attn, "_gdn_fused_in_proj_weight")


def test_fuse_gdn_input_projections_refreshes_replaced_weights(monkeypatch):
    _patch_fused_gdn_test(monkeypatch)
    model, attn = _make_fused_gdn_model()
    assert fuse_gdn_input_projections(model) == 1
    fused = attn._gdn_fused_in_proj_weight
    fused_ptr = fused.data_ptr()
    replacement_qkvz = torch.full((6, 4), 7.0, dtype=torch.bfloat16)
    replacement_ba = torch.full((2, 4), 9.0, dtype=torch.bfloat16)
    attn.in_proj_qkvz.weight = nn.Parameter(replacement_qkvz)
    attn.in_proj_ba.weight = nn.Parameter(replacement_ba)

    assert fuse_gdn_input_projections(model) == 1

    assert attn._gdn_fused_in_proj_weight is fused
    assert fused.data_ptr() == fused_ptr
    assert attn.in_proj_qkvz.weight.data_ptr() == fused_ptr
    torch.testing.assert_close(fused[:6], replacement_qkvz)
    torch.testing.assert_close(fused[6:], replacement_ba)


def test_fuse_gdn_input_projections_survives_layerwise_reload(monkeypatch):
    _patch_fused_gdn_test(monkeypatch)
    model, attn = _make_fused_gdn_model()
    record_metadata_for_reloading(model)
    assert fuse_gdn_input_projections(model) == 1
    fused = attn._gdn_fused_in_proj_weight
    fused_ptr = fused.data_ptr()
    qkvz_ptr = attn.in_proj_qkvz.weight.data_ptr()
    ba_ptr = attn.in_proj_ba.weight.data_ptr()
    loaded_qkvz = torch.full((6, 4), -3.0, dtype=torch.bfloat16)
    loaded_ba = torch.full((2, 4), 5.0, dtype=torch.bfloat16)

    initialize_layerwise_reload(model)
    attn.in_proj_qkvz.weight.weight_loader(attn.in_proj_qkvz.weight, loaded_qkvz)
    attn.in_proj_ba.weight.weight_loader(attn.in_proj_ba.weight, loaded_ba)
    model.process_weights_after_loading = lambda: fuse_gdn_input_projections(model)
    finalize_layerwise_reload(model, model_config=None)

    assert attn._gdn_fused_in_proj_weight is fused
    assert fused.data_ptr() == fused_ptr
    assert attn.in_proj_qkvz.weight.data_ptr() == qkvz_ptr
    assert attn.in_proj_ba.weight.data_ptr() == ba_ptr
    torch.testing.assert_close(attn.in_proj_qkvz.weight, loaded_qkvz)
    torch.testing.assert_close(attn.in_proj_ba.weight, loaded_ba)
    torch.testing.assert_close(fused[:6], loaded_qkvz)
    torch.testing.assert_close(fused[6:], loaded_ba)


def test_fuse_gdn_input_projections_survives_direct_reload(monkeypatch):
    _patch_fused_gdn_test(monkeypatch)
    model, attn = _make_fused_gdn_model()
    record_checkpoint_layout(model)
    assert fuse_gdn_input_projections(model) == 1
    fused = attn._gdn_fused_in_proj_weight
    fused_ptr = fused.data_ptr()
    loaded_qkvz = torch.full((6, 4), -2.0, dtype=torch.bfloat16)
    loaded_ba = torch.full((2, 4), 4.0, dtype=torch.bfloat16)

    begin_direct_reload(model)
    with torch.no_grad():
        attn.in_proj_qkvz.weight.copy_(loaded_qkvz)
        attn.in_proj_ba.weight.copy_(loaded_ba)
    assert fuse_gdn_input_projections(model) == 1

    assert attn._gdn_fused_in_proj_weight is fused
    assert fused.data_ptr() == fused_ptr
    assert attn.in_proj_qkvz.weight.data_ptr() == fused_ptr
    torch.testing.assert_close(fused[:6], loaded_qkvz)
    torch.testing.assert_close(fused[6:], loaded_ba)
