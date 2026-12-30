# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from vllm.config.load import LoadConfig
from vllm.config.model import ModelConfig
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4Config
from vllm.model_executor.model_loader.weight_utils import get_quant_config

from vllm_ascend import platform
from vllm_ascend.device.hardware_profile import WeightFormat
from vllm_ascend.quantization.configs import AscendSailMxFp4Fp8Config, modelslim_config


@pytest.mark.parametrize("requested", [None, "mxfp4", "sail_mxfp4_fp8"])
@pytest.mark.parametrize("nested", [False, True])
def test_vllm_selects_sail_and_preserves_modelslim_identity(monkeypatch, requested, nested):
    metadata = {"quant_method": "mxfp4", "fp8_channelwise_layers": ["proj"], "ignore": ["lm_head"]}
    original = deepcopy(metadata)
    text = SimpleNamespace(model_type="glm_loop_text", quantization_config=metadata)
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="glm_loop", text_config=text) if nested else text,
        hf_text_config=text,
        model_arch_config=deepcopy(text),
        quantization=requested,
        quantization_config=None,
    )
    monkeypatch.setattr(
        platform, "get_current_hardware_profile", lambda: SimpleNamespace(supports_weight_format=lambda fmt: True)
    )
    ModelConfig._verify_quantization(model)
    assert model.quantization == "sail_mxfp4_fp8"
    cls = get_quantization_config(model.quantization)
    assert cls is AscendSailMxFp4Fp8Config
    direct = cls(metadata)
    parsed = get_quant_config(model, LoadConfig())
    assert type(direct) is type(parsed) is cls
    assert direct.get_name() == parsed.get_name() == "ascend"
    assert (
        direct.quant_description
        == parsed.quant_description
        == {"group_size": 32, "proj.weight": "W8A8FP8_DYNAMIC", "lm_head.weight": "FLOAT"}
    )
    assert text.quantization_config == model.model_arch_config.quantization_config == original


@pytest.mark.parametrize(
    "metadata,requested",
    [
        (None, None),
        ({"quant_method": "mxfp4"}, None),
        ({"quant_method": "mxfp4", "config_groups": {"experts": {}}}, None),
        ({"quant_method": "fp8", "fp8_channelwise_layers": ["proj"]}, None),
        ({"quant_method": "mxfp4", "fp8_channelwise_layers": ["proj"]}, "fp8"),
    ],
)
def test_sail_leaves_other_formats_and_explicit_requests_alone(metadata, requested):
    assert get_quantization_config("mxfp4") is Mxfp4Config
    assert AscendSailMxFp4Fp8Config.override_quantization_method(metadata, requested) is None


def test_explicit_sail_requires_embedded_metadata():
    with pytest.raises(ValueError, match="embedded"):
        AscendSailMxFp4Fp8Config()


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"config_groups": {}},
        {"config_groups": None},
        {"fp8_channelwise_layers": ["proj"], "config_groups": {}},
        {"fp8_channelwise_layers": []},
        {"fp8_channelwise_layers": ["mlp.experts.0.gate_proj"]},
        {"fp8_channelwise_layers": ["proj"], "ignore": ["proj"]},
        {"fp8_channelwise_layers": ["proj"], "ignore": None},
        {"fp8_channelwise_layers": ["proj"], "group_size": 64},
    ],
)
def test_reject_invalid_or_conflicting_layouts(metadata):
    with pytest.raises(ValueError):
        AscendSailMxFp4Fp8Config.from_config({"quant_method": "mxfp4", **metadata})


def test_channelwise_config_requires_a_supported_moe_layout():
    config = AscendSailMxFp4Fp8Config.from_config({"quant_method": "mxfp4", "fp8_channelwise_layers": ["proj"]})
    with pytest.raises(ValueError, match="supported expert layout"):
        config.maybe_update_config("unused", SimpleNamespace(model_type="other"))


def test_device_check_is_scoped_to_sail(monkeypatch):
    # vLLM appends custom keys to the active platform on registration.
    # The CPU test suite can reload the NPU platform module afterwards.
    monkeypatch.setattr(platform.NPUPlatform, "supported_quantization", ["ascend", "sail_mxfp4_fp8"])
    profile = SimpleNamespace(supports_weight_format=lambda fmt: fmt != WeightFormat.MXFP4)
    monkeypatch.setattr(platform, "get_current_hardware_profile", lambda: profile)
    platform.NPUPlatform.verify_quantization("ascend")
    with pytest.raises(ValueError, match="MXFP4 weight support"):
        platform.NPUPlatform.verify_quantization("sail_mxfp4_fp8")
    profile.supports_weight_format = lambda fmt: fmt == WeightFormat.MXFP4
    platform.NPUPlatform.verify_quantization("sail_mxfp4_fp8")


@pytest.mark.parametrize("missing", [None, "weight", "weight_scale"])
def test_channelwise_stacked_shards(monkeypatch, missing):
    runtime = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_loop_text")))
    monkeypatch.setattr(modelslim_config, "get_current_vllm_config", lambda: runtime)
    config = AscendSailMxFp4Fp8Config.from_config(
        {"quant_method": "mxfp4", "fp8_channelwise_layers": ["mlp.gate_proj", "mlp.up_proj"]}
    )
    config.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    layer = MergedColumnParallelLinear.__new__(MergedColumnParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.output_sizes = [4, 4]
    layer.shard_ids = (0, 1)
    layer.loaded_shard_ids = {}
    layer.padding_size = 0
    layer.tp_rank, layer.tp_size = 0, 1
    method = config.get_quant_method(layer, "mlp.gate_up_proj")
    method.create_weights(layer, 4, [4, 4], 4, 8, torch.bfloat16, weight_loader=layer.weight_loader)
    assert "weight_scale" not in method.get_computed_params()
    for shard in (0, 1):
        for name, tensor in (("weight", torch.eye(4).to(torch.float8_e4m3fn)), ("weight_scale", torch.ones(4, 1))):
            param = getattr(layer, name)
            param.weight_loader(param, tensor, 0 if name == missing else shard)
    if missing:
        with pytest.raises(ValueError, match=f"gate_up_proj.*{missing} "):
            method.process_weights_after_loading(layer)
    else:
        method.process_weights_after_loading(layer)
        torch.testing.assert_close(layer.weight_scale, torch.ones(8))
