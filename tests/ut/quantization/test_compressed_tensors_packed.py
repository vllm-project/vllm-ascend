# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU checks for the checkpoint conversion boundary, without plugin startup."""

import runpy
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

# This module intentionally has no vLLM/NPU dependency. It can also run with
# --confcutdir=tests/ut/quantization in a standalone torch CPU environment.
_path = Path(__file__).resolve().parents[3] / "vllm_ascend/quantization/compressed_tensors_packed.py"
_ascend_package = ModuleType("vllm_ascend")
_ascend_package.__path__ = [str(_path.parent.parent)]
_quant_package = ModuleType("vllm_ascend.quantization")
_quant_package.__path__ = [str(_path.parent)]
with patch.dict(sys.modules, {"vllm_ascend": _ascend_package, "vllm_ascend.quantization": _quant_package}):
    _spec = spec_from_file_location("vllm_ascend.quantization.compressed_tensors_packed", _path)
    assert _spec is not None and _spec.loader is not None
    _module = module_from_spec(_spec)
    sys.modules[_spec.name] = _module
    _spec.loader.exec_module(_module)
    _spec = spec_from_file_location("ct_glm_loader_fixture", _path.parents[1] / "models/glm5next/ct_loader.py")
    assert _spec is not None and _spec.loader is not None
    _glm_module = module_from_spec(_spec)
    _spec.loader.exec_module(_glm_module)
unpack_packed_moe_weights = _module.unpack_packed_moe_weights
prepare_glm_mlp_weights = _glm_module.prepare_glm_mlp_weights


@pytest.mark.parametrize(
    "mlp,projection",
    [("mlp", "gate_proj"), ("mlp.shared_experts", "up_proj"), ("mlp.experts.287", "down_proj")],
)
def test_mlp_tensor_values_and_loader_kwargs_pass_through(mlp, projection):
    tensor = torch.arange(16, dtype=torch.int8).reshape(4, 4)
    kwargs = {"sentinel": object()}
    name = f"model.language_model.layers.45.{mlp}.{projection}.weight"
    entry = next(prepare_glm_mlp_weights([(name, tensor, kwargs)]))
    assert entry[0] == name and entry[1] is tensor and entry[2] is kwargs


def test_float_kpool_alias_is_streaming_and_preserves_tensor_and_kwargs():
    tensor = torch.ones((4, 16), dtype=torch.bfloat16)
    kwargs = {"sentinel": object()}

    def weights():
        yield "model.layers.45.self_attn.indexer.index_kpool_compress_gate.weight", tensor, kwargs
        raise RuntimeError("Next shard has not been opened")

    converted = prepare_glm_mlp_weights(weights())
    name, actual, actual_kwargs = next(converted)
    assert name == "model.layers.45.self_attn.indexer.index_kpool_compress_gate"
    assert actual is tensor and actual_kwargs is kwargs
    with pytest.raises(RuntimeError, match="Next shard"):
        next(converted)


def test_duplicate_bare_and_linear_kpool_aliases_are_rejected():
    name = "layers.11.self_attn.indexer.index_kpool_compress_gate"
    tensor = torch.ones((4, 16), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Duplicate KPool"):
        list(prepare_glm_mlp_weights([(name, tensor), (name + ".weight", tensor)]))


def test_non_ct_loader_leaves_native_checkpoint_stream_untouched():
    model = torch.nn.Module()
    weights = iter([("layers.0.self_attn.kv_b_proj.weight", torch.ones(4, 4))])
    assert _glm_module.prepare_glm_packed_weights(model, weights) is weights


@pytest.mark.parametrize("method", ["ascend", "fp8", "compressed-tensors"])
def test_native_modelslim_and_float_ct_formats_do_not_enter_mlp_only_validation(method):
    model = torch.nn.Module()
    model.quant_config = SimpleNamespace(
        get_name=lambda: method,
        target_scheme_map={
            "Linear": {"weights": SimpleNamespace(type="float"), "input_activations": SimpleNamespace(type="float")}
        },
    )
    weights = iter([("layers.0.self_attn.kv_b_proj.weight_scale_inv", torch.ones(4))])
    assert _glm_module.prepare_glm_packed_weights(model, weights) is weights


def test_model_owned_loader_keeps_packed_expert_codes_scales_and_kwargs():
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    model.experts.scheme = SimpleNamespace(is_ct_packed=True, ct_packed_output=True)
    model.config = SimpleNamespace(hidden_size=19, moe_intermediate_size=10)
    codes = ((torch.arange(190).reshape(10, 19) % 16) - 8).to(torch.int8)
    scale = torch.ones(10, 1, dtype=torch.bfloat16)
    kwargs = {"sentinel": object()}
    stem = "layers.11.mlp.experts.0.gate_proj"
    result = list(
        _glm_module.prepare_glm_packed_weights(
            model,
            [
                (stem + ".weight_shape", torch.tensor([10, 19])),
                (stem + ".weight_packed", pack_to_int32(codes, 4), kwargs),
                (stem + ".weight_scale", scale),
            ],
        )
    )
    assert result[0][0] == stem + ".weight" and result[0][2] is kwargs
    assert result[0][1].shape == (5, 19)
    torch.testing.assert_close(_module.unpack_output_int4(result[0][1]), codes, rtol=0, atol=0)
    assert result[1][0] == stem + ".weight_scale" and result[1][1] is scale


@pytest.mark.parametrize("shape,metadata_first", [((1, 8), False), ((7, 19), True), ((19, 10), False)])
def test_ct_codes_and_scales_are_preserved(shape, metadata_first):
    codes = (torch.arange(shape[0] * shape[1]).reshape(shape) % 16 - 8).to(torch.int8)
    scale = torch.full((shape[0], 1), 0.003, dtype=torch.bfloat16)
    weights = [
        ("2.gate_proj.weight_packed", pack_to_int32(codes, 4)),
        ("2.gate_proj.weight_shape", torch.tensor(shape)),
    ]
    if metadata_first:
        weights.reverse()
    weights.append(("2.gate_proj.weight_scale", scale))
    result = dict(unpack_packed_moe_weights(weights, {"gate_proj": shape}))
    assert set(result) == {"2.gate_proj.weight", "2.gate_proj.weight_scale"}
    assert torch.equal(result["2.gate_proj.weight"], codes)
    assert result["2.gate_proj.weight"].is_contiguous()
    assert result["2.gate_proj.weight"].device.type == "cpu"
    assert result["2.gate_proj.weight_scale"] is scale


def test_ct_signed_offset_encoding():
    # CT stores unsigned nibbles of (code + 8), rather than two's complement.
    packed = torch.tensor([[0, -1]], dtype=torch.int32)
    result = dict(unpack_packed_moe_weights([("0.up_proj.weight_packed", packed)], {"up_proj": (1, 16)}))
    assert result["0.up_proj.weight"].tolist() == [[-8] * 8 + [7] * 8]


@pytest.mark.parametrize(
    "name,tensor",
    [
        ("0.gate_proj.weight_packed", torch.zeros(7, 3, dtype=torch.int8)),
        ("0.gate_proj.weight_packed", torch.zeros(7, 2, dtype=torch.int32)),
        ("0.gate_proj.weight_shape", torch.tensor([7, 18])),
        ("gate_proj.weight_packed", torch.zeros(7, 3, dtype=torch.int32)),
    ],
)
def test_invalid_layout_is_rejected(name, tensor):
    with pytest.raises(ValueError):
        list(unpack_packed_moe_weights([(name, tensor)], {"gate_proj": (7, 19)}))


def test_conversion_is_streaming():
    def weights():
        yield "0.gate_proj.weight_packed", torch.zeros(7, 3, dtype=torch.int32)
        raise RuntimeError("Next shard has not been read")

    converted = unpack_packed_moe_weights(weights(), {"gate_proj": (7, 19)})
    name, codes = next(converted)
    assert name == "0.gate_proj.weight" and codes.shape == (7, 19)
    with pytest.raises(RuntimeError, match="Next shard"):
        next(converted)


@pytest.mark.parametrize(
    "name,integer_weight",
    [
        ("layers.11.self_attn.q_a_proj.weight", True),
        ("layers.11.self_attn.kv_b_proj.weight_scale", False),
        ("layers.11.self_attn.indexer.index_kpool_compress_gate.weight", True),
        ("layers.11.mlp.gate.weight_scale", False),
        ("lm_head.weight_scale", False),
        ("visual.blocks.0.attn.qkv.weight_scale", False),
        ("model.layers.45.eh_proj.weight_scale", False),
    ],
)
def test_mlp_only_rejects_non_mlp_quantization(name, integer_weight):
    value = torch.ones(4, 4, dtype=torch.int8) if integer_weight else torch.ones(4)
    with pytest.raises(ValueError, match="MLP-only|floating KPool"):
        list(prepare_glm_mlp_weights([(name, value)]))


def test_common_conversion_import_keeps_optional_runtimes_unloaded():
    with patch.dict(sys.modules, {"compressed_tensors": None, "vllm": None, "torch_npu": None}):
        functions = runpy.run_path(str(_path))
        codes = (torch.arange(32).reshape(4, 8) % 16 - 8).to(torch.int8)
        packed = functions["pack_output_int4"](codes)
        assert torch.equal(functions["unpack_output_int4"](packed), codes)


@pytest.mark.parametrize("n,k,strided", [(2, 1, False), (4, 8, False), (10, 19, True), (2, 256, True)])
def test_direct_repack_is_bit_exact_with_padding_and_strides(n, k, strided):
    codes = (torch.arange(n * k).reshape(n, k) % 16 - 8).to(torch.int8)
    packed = pack_to_int32(codes, 4)
    if strided:
        storage = torch.empty(n, 2 * packed.shape[1], dtype=torch.int32)
        storage[:, ::2].copy_(packed)
        packed = storage[:, ::2]
    actual = _module.repack_ct_int4(packed, (n, k))
    assert actual.dtype == torch.int8 and actual.is_contiguous()
    assert torch.equal(actual, _module.pack_output_int4(codes))


@pytest.mark.parametrize(
    "packed,shape",
    [
        (torch.zeros(3, 1, dtype=torch.int32), (3, 8)),
        (torch.zeros(2, 1, dtype=torch.int8), (2, 8)),
        (torch.zeros(2, 2, dtype=torch.int32), (2, 8)),
    ],
)
def test_direct_repack_rejects_invalid_inputs(packed, shape):
    with pytest.raises(ValueError, match="Direct CT repack"):
        _module.repack_ct_int4(packed, shape)


def test_mapping_index_preserves_order_replicas_and_projection_selection():
    mapping = [("experts.w13_", f"experts.{i}.gate_proj.", i, "w1") for i in range(288)]
    mapping += [("experts.w13_", "experts.1.gate_proj.", 288, "w1")]
    indexed = _glm_module.index_expert_mapping(mapping)
    for expert in (0, 1, 11, 72, 143, 287):
        name = f"model.layers.45.mtp_block.mlp.experts.{expert}.gate_proj.weight_scale"
        old = [entry for entry in mapping if entry[1] in name]
        new = [entry for entry in _glm_module.expert_mapping_candidates(mapping, indexed, name) if entry[1] in name]
        assert new == old
    assert len(indexed["1"]) == 2


def test_unknown_mapping_and_nonexpert_fall_back_to_original_scan():
    mapping = [("experts.w13_", "experts.1.gate_proj.", 1, "w1")]
    assert _glm_module.index_expert_mapping([("w", "experts.gate_up_proj", 0, "w1")]) is None
    index = _glm_module.index_expert_mapping(mapping)
    assert _glm_module.expert_mapping_candidates(mapping, index, "layers.0.mlp.down_proj.weight") is mapping
    assert _glm_module.expert_mapping_candidates(mapping, None, "layers.0.mlp.experts.1.gate_proj.weight") is mapping
