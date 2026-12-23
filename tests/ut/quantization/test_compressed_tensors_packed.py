# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Exercise both GLM checkpoint paths through the upstream RoutedExperts loader."""

from itertools import chain
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

from vllm_ascend.models.glm5next import model, mtp
from vllm_ascend.models.glm5next.ct_loader import glm5next_packed_mapping, prepare_glm_packed_weights
from vllm_ascend.quantization import compressed_tensors_packed as ct
from vllm_ascend.quantization.configs.compressed_tensors_config import AscendCompressedTensorsConfig
from vllm_ascend.quantization.methods.w4a8 import w4a8

W4A8 = w4a8.AscendW4A8DynamicFusedMoEMethod


@pytest.fixture
def config():
    def group(target, bits):
        return dict(
            targets=[target],
            format="pack-quantized" if bits == 4 else "int-quantized",
            weights=dict(num_bits=bits, type="int", strategy="channel", symmetric=True),
            input_activations=dict(num_bits=8, type="int", strategy="token", dynamic=True, symmetric=True),
        )

    groups = {
        "routed": group(r"re:.*\.mlp\.experts\.\d+\.(gate|up|down)_proj$", 4),
        "dense": group(r"re:.*\.mlp\.(gate|up|down)_proj$", 8),
        "shared": group(r"re:.*\.mlp\.shared_experts\.(gate|up|down)_proj$", 8),
    }
    cfg = AscendCompressedTensorsConfig.from_config(dict(format="mixed-precision", config_groups=groups))
    cfg.packed_modules_mapping = glm5next_packed_mapping()
    with (
        patch("vllm_ascend.quantization.configs.compressed_tensors_config.get_current_vllm_config_or_none") as runtime,
        patch.object(W4A8, "__init__", return_value=None),
    ):
        runtime.return_value.model_config.hf_text_config.model_type = "glm5_next_text"
        yield cfg


def test_packed_scope(config, packed_model):
    layer = packed_model.layers[0]
    for prefix in ("layers.0.mlp", "layers.1.mlp.shared_experts"):
        assert config.get_scheme_dict(layer, prefix + ".gate_up_proj")["weights"].num_bits == 8
    name = "layers.1.mlp.experts.0.gate_proj"
    weights, inputs, _ = config._get_quant_args(layer, name)
    config.quant_format = "pack-quantized"
    assert config._create_scheme_for_layer_type(weights, inputs, None, "moe").is_ct_packed
    with pytest.raises(NotImplementedError, match="routed MoE"):
        config._get_linear_scheme(layer, name)
    with patch("vllm_ascend.quantization.configs.compressed_tensors_config.get_current_vllm_config_or_none") as ctx:
        for family in ("glm5_next", "glm5_next_mtp"):
            ctx.return_value.model_config.hf_text_config.model_type = family
            assert config._get_moe_scheme(layer, name).is_ct_packed
        ctx.return_value.model_config.hf_text_config.model_type = "other_moe"
        for runtime in (ctx.return_value, None):
            ctx.return_value = runtime
            with pytest.raises(NotImplementedError, match="GLM"):
                config._get_moe_scheme(layer, name)


@pytest.mark.parametrize("ignore", [r"re:.*\.experts\..*", r"re:language_model\.model\.layers\.1\.mlp\.experts\..*"])
def test_ignored_layer_passthrough(config, ignore, packed_model):
    config.ignore = [ignore]
    layer = packed_model.layers[0]
    layer.scheme = config._get_moe_scheme(layer, "language_model.model.layers.1.mlp.experts.0.gate_proj")
    assert layer.scheme is None
    assert bool(config._get_moe_scheme(layer, "model.layers.2.mlp.experts.0.gate_proj")) == ("layers" in ignore)
    config.target_scheme_map[r"re:.*\.self_attn\.q_a_proj$"] = config.get_scheme_dict(layer, "layers.0.mlp.up_proj")
    item = ("layers.0.self_attn.q_a_proj.weight_scale", torch.ones(8, 1))
    layer._mlp_is_moe = False
    assert next(prepare_glm_packed_weights(packed_model, [item])) is item


@pytest.mark.parametrize("ignore", [r"1\..*", r"\d+\.down_proj", r"0\.gate_proj", None])
def test_mixed_experts_rejected(config, ignore, packed_model):
    layer = packed_model.layers[0]
    if ignore:
        config.ignore = [r"re:.*\.experts\." + ignore + "$"]
    else:
        group = next(iter(config.target_scheme_map.values()))
        config.target_scheme_map = {r"re:.*\.experts\.\d+\.gate_proj$": group}
    with pytest.raises(NotImplementedError, match="uniform"):
        config._get_moe_scheme(layer, "layers.0.mlp.experts.0.gate_proj")


def _make_experts(tp_size, tp_rank, local_ids, compact):
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.layer_name = "model.layers.0.mlp.experts"
    for proj in ("gate", "up", "down"):
        setattr(layer, f"ckpt_{proj}_proj_name", f"{proj}_proj")
    layer.is_fused_checkpoint_transposed = False
    layer.moe_config = SimpleNamespace(
        num_experts=4,
        num_logical_experts=4,
        ep_size=4 // len(local_ids),
        is_act_and_mul=True,
        tp_rank=tp_rank,
        moe_parallel_config=SimpleNamespace(tp_size=tp_size),
        tp_shard_with_padding=False,
    )
    slots = {expert_id: slot for slot, expert_id in enumerate(local_ids)}
    layer.expert_map_manager = SimpleNamespace(
        num_fused_shared_experts=0, map_global_to_local=lambda i: slots.get(i, -1)
    )
    layer.quant_config = SimpleNamespace(get_name=lambda: "compressed-tensors")
    layer.quant_method = SimpleNamespace()
    layer.shared_expert_online_loader = None
    method = layer.scheme = W4A8.__new__(W4A8)
    method.is_ct_packed = compact
    method.quant_method = "compressed-tensors"
    dims = (len(local_ids), 32 // tp_size, 64)
    tensors = method.get_weight(*dims, torch.bfloat16)
    tensors.update(method.get_dynamic_quant_param_compressed_tensors(*dims))
    for name, tensor in tensors.items():
        parameter = torch.nn.Parameter(tensor.zero_(), False)
        parameter.weight_loader = layer.weight_loader
        if name.endswith("scale"):
            parameter.quant_method = "channel"
        layer.register_parameter(name, parameter)
    return layer


@pytest.mark.parametrize("is_mtp", [False, True])
@pytest.mark.parametrize("tp,rank,local_ids", [(1, 0, (0, 1, 2, 3)), (2, 1, (1, 3)), (4, 3, (0, 2)), (8, 7, (1, 3))])
@pytest.mark.parametrize(
    "omit,metadata_first", [(None, False), (None, True), ("weight_packed", False), ("weight_scale", True)]
)
def test_glm_expert_loading(config, is_mtp, tp, rank, local_ids, omit, metadata_first, monkeypatch):
    cls = mtp.Glm5NextMTP if is_mtp else model.Glm5NextModel
    glm = cls.__new__(cls)
    torch.nn.Module.__init__(glm)
    glm.config = SimpleNamespace(n_routed_experts=4, hidden_size=64, moe_intermediate_size=32, num_hidden_layers=2)
    glm.config.num_nextn_predict_layers = 1
    glm.config.layer_types = None
    glm.quant_config = config
    block = torch.nn.Module()
    if is_mtp:
        glm.model = torch.nn.Module()
        glm.model.mtp_start_layer_idx, glm.model.num_mtp_layers = 2, 1
        glm.is_rot_weight_used = False
        glm.model.layers = torch.nn.ModuleDict({"2": torch.nn.Module()})
        glm.model.layers["2"].mtp_block = block
    else:
        glm.layers = torch.nn.ModuleList([block])
    prefix = "model.layers.2.mtp_block.mlp" if is_mtp else "layers.0.mlp"
    incoming = "model.language_model.layers.2.mlp" if is_mtp else prefix
    mlp = block.mlp = torch.nn.Module()
    mlp.experts = torch.nn.Module()
    layer = mlp.experts.routed_experts = _make_experts(tp, rank, local_ids, compact=True)
    layer.scheme = config._get_moe_scheme(layer, f"{prefix}.experts.0.gate_proj")
    assert layer.scheme.is_ct_packed
    weights, raw, metadata = [], [], []
    rng = torch.Generator().manual_seed(42)
    for expert in range(4):
        for index, proj in enumerate(("gate", "up", "down"), 1):
            stem = f"{expert}.{proj}_proj."
            name = f"{incoming}.experts.{stem}"
            shape = (64, 32) if proj == "down" else (32, 64)
            codes = torch.randint(-8, 8, shape, dtype=torch.int8, generator=rng)
            scale = (torch.arange(shape[0]) + expert + index).bfloat16()[:, None]
            raw.extend([(stem + "weight", codes), (stem + "weight_scale", scale)])
            weights.extend([(name + "weight_packed", pack_to_int32(codes, 4)), (name + "weight_scale", scale)])
            metadata.append((name + "weight_shape", torch.tensor(shape)))

    mlp.shared_experts = torch.nn.Module()
    fused = mlp.shared_experts.gate_up_proj = torch.nn.Module()
    shared = {}
    for suffix, width, dtype in (("weight", 64, torch.int8), ("weight_scale", 1, torch.bfloat16)):
        key = f"{prefix}.shared_experts.gate_up_proj.{suffix}"
        shared[key] = torch.arange(8 * width).reshape(8, width).to(dtype)
        param = torch.nn.Parameter(torch.zeros_like(shared[key]), False)
        param.weight_loader = lambda p, value, shard: p.data.chunk(2)[shard].copy_(value)
        fused.register_parameter(suffix, param)
        for proj, value in zip(("gate", "up"), shared[key].chunk(2)):
            weights.append((f"{incoming}.shared_experts.{proj}_proj.{suffix}", value))

    other = "model.language_model.layers.0" if is_mtp else "layers.2"
    weights.append((f"{other}.mlp.experts.0.gate_proj.weight_packed", torch.ones(1)))
    if omit:
        # A failed attempt must not supply the missing gate shard on retry.
        if metadata_first:
            with pytest.raises(ValueError, match="Incomplete"):
                glm.load_weights(item for item in weights if not item[0].endswith("down_proj.weight_scale"))
                layer.scheme.process_weights_after_loading_compressed_tensors(layer)
        else:
            bad = (weights[1][0], torch.ones(3, 1))
            with pytest.raises(ValueError, match="floating scale"):
                glm.load_weights(chain(weights, [bad]))
        weights = [item for item in weights if not item[0].endswith(f".experts.{local_ids[0]}.gate_proj.{omit}")]
    with patch.object(ct, "repack_ct_int4", wraps=ct.repack_ct_int4) as convert:
        if metadata_first:
            loaded = glm.load_weights(chain(metadata, weights[:12])) | glm.load_weights(iter(weights[12:]))
        else:
            loaded = glm.load_weights(chain(weights, metadata))
        assert convert.call_count == 12 - (omit == "weight_packed")
    if omit:
        with pytest.raises(ValueError, match="Incomplete"):
            layer.scheme.process_weights_after_loading_compressed_tensors(layer)
        return
    params = dict(glm.named_parameters())
    for key, expected in shared.items():
        assert key in loaded and torch.equal(params[key], expected)
    # Compare to native expanded loading with the same TP shard and EP placement.
    reference = _make_experts(tp, rank, local_ids, compact=False)
    assert set(reference.load_weights(raw)) == set(dict(reference.named_parameters()))
    for name, value in reference.named_parameters():
        actual = getattr(layer, name)
        if name.endswith("_weight"):
            actual = torch.stack([ct.unpack_output_int4(w) for w in actual])
        torch.testing.assert_close(actual, value, rtol=0, atol=0)
    _check_postload(layer, reference, 32 // tp, monkeypatch)
    assert not glm._ct_loaded and not hasattr(layer, "_ct_loaded")
    if is_mtp:
        assert not glm.has_own_lm_head and not glm.has_own_embed_tokens
        for incomplete in ([], metadata):
            with pytest.raises(ValueError, match="weights missing"):
                glm.load_weights(iter(incomplete))


class FloatAllocations(TorchDispatchMode):
    largest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in torch.utils._pytree.tree_leaves(result):
            if isinstance(tensor, torch.Tensor) and tensor.dtype == torch.float32:
                self.largest = max(self.largest, tensor.numel())
        return result


def test_single_byte_output_has_unit_stride_and_checks_scale_shape():
    weight = torch.zeros(3, 1, 7, dtype=torch.int8)
    output, _ = ct.process_expert_matrix(weight, torch.ones(3, 2, 1))
    assert output.stride() == (7, 1, 1)
    with pytest.raises(ValueError, match="scale/layout"):
        ct.process_expert_matrix(weight, torch.ones(3, 1, 1))


@pytest.mark.parametrize("width,hidden", [(15, 32), (2, 32), (16, 34)])
def test_invalid_packed_partitions(width, hidden, packed_model):
    with pytest.raises(ValueError, match="divisible"):
        packed_model.layers[0].scheme.get_weight(3, width, hidden, torch.bfloat16)


def _check_postload(layer, reference, width, monkeypatch):
    cast = Mock(side_effect=lambda value, fmt: value)
    monkeypatch.setattr(w4a8.torch_npu, "npu_format_cast", cast)
    monkeypatch.setattr(torch.Tensor, "npu", lambda x: x, raising=False)
    monkeypatch.setattr(w4a8, "draft_megamoe_requires_mxfp", lambda: True)

    experts = layer.w13_weight.size(0)
    assert layer.w13_weight.shape == (experts, width, 64) and layer.w2_weight.shape == (experts, 32, width)
    existing = layer.w13_scale_bias = torch.nn.Parameter(torch.full((experts, 2 * width), float("nan")), False)
    address = existing.data_ptr()
    for target in (reference, layer):
        target.scheme.quant_method = "compressed-tensors"
        target.scheme.use_expert_weight_list = False
        with FloatAllocations() as allocations:
            target.scheme.process_weights_after_loading(target)
    assert 0 < allocations.largest <= 2 * width * 64
    assert [call.args[1] for call in cast.call_args_list] == [29] * 4
    assert layer.w13_scale_bias is existing and existing.data_ptr() == address
    torch.testing.assert_close(layer.state_dict(), reference.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("n,k", [(2, 1), (4, 8), (10, 19), (2, 256)])
def test_repack_strided_padded_input(n, k):
    codes = (torch.arange(n * k).reshape(n, k) % 16 - 8).to(torch.int8)
    packed = pack_to_int32(codes, 4)
    strided = torch.empty(packed.shape[1], n, dtype=torch.int32).t().copy_(packed)
    assert strided.stride(-1) != 1 and strided.is_contiguous() == (k <= 8)
    with torch.device("meta"):
        actual = ct.repack_ct_int4(strided, (n, k))
    assert actual.device.type == "cpu"
    assert actual.is_contiguous() and torch.equal(actual, (codes[0::2] & 15) | (codes[1::2] << 4))
    assert torch.equal(ct.unpack_output_int4(actual), codes)


@pytest.fixture
def packed_model(config):
    glm = torch.nn.Module()
    glm.quant_config = config
    glm.config = SimpleNamespace(hidden_size=8, moe_intermediate_size=4, mlp_layer_types=["dense", "sparse"])
    glm.start_layer, glm.end_layer, glm._ct_layer_prefix = 0, 1, "language_model.model.layers"
    glm.layers = torch.nn.ModuleList([_make_experts(1, 0, (0, 1, 2, 3), True)])
    glm.layers[0].scheme = config._get_moe_scheme(glm.layers[0], "layers.0.mlp.experts.0.gate_proj")
    return glm


def test_checkpoint_stream_preserves_kwargs(packed_model):
    codes = torch.tensor([[-8, -1, 0, 7], [7, 0, -1, -8]], dtype=torch.int8)
    packed_model.config = SimpleNamespace(hidden_size=4, moe_intermediate_size=2)
    stem, kwargs = "layers.0.mlp.experts.1.gate_proj", {"sentinel": object()}
    foreign = ("layers.1.mlp.experts.1.gate_proj.weight_packed", torch.ones(1))
    entry = (stem + ".weight_packed", pack_to_int32(codes, 4), kwargs)
    stream = prepare_glm_packed_weights(packed_model, [foreign, entry])
    assert next(stream) is foreign
    name, value, extra = next(stream)
    assert name == stem + ".weight" and extra is kwargs
    assert value.view(torch.uint8).tolist() == [[0x78, 0x0F, 0xF0, 0x87]]


@pytest.mark.parametrize(
    "name,tensor",
    [
        ("0.gate_proj.weight_scale", torch.ones(3, 1)),
        ("0.gate_proj.weight_scale", torch.ones(4)),
        ("0.gate_proj.weight_scale", torch.ones(4, 1, dtype=torch.int8)),
        ("0.gate_proj.weight", torch.ones(4, 8)),
        ("0.gate_proj.weight_packed", torch.zeros(4, 1, dtype=torch.int8)),
        ("0.gate_proj.weight_packed", torch.zeros(4, 2, dtype=torch.int32)),
        ("0.gate_proj.weight_shape", torch.tensor([4, 7])),
        ("0.gate_proj.weight_shape", torch.tensor([4, 8], dtype=torch.int32)),
        ("gate_proj.weight_packed", torch.zeros(4, 1, dtype=torch.int32)),
    ],
)
def test_invalid_layout(name, tensor, packed_model):
    with pytest.raises(ValueError):
        list(prepare_glm_packed_weights(packed_model, [("layers.0.mlp.experts." + name, tensor)]))


@pytest.mark.parametrize(
    "name", ["attn.q.weight", "mlp.gate.weight_scale", "lm_head.weight_scale", "hc_ffn_fn", "index_kpool_compress_gate"]
)
@pytest.mark.parametrize("dense", [False, True])
def test_only_packed_ct_enforces_mlp_scope(name, packed_model, dense):
    if dense:
        packed_model.layers[0].scheme = None
        packed_model.layers[0]._mlp_is_moe = False
    entries = [("layers.0." + name, torch.ones(4, dtype=torch.int8))]
    with pytest.raises(ValueError, match="MLP-only|mHC"):
        list(prepare_glm_packed_weights(packed_model, entries))


def test_kpool_must_be_unique(packed_model):
    entry = ("layers.0.self_attn.indexer.index_kpool_compress_gate", torch.ones(4), {})
    stream = prepare_glm_packed_weights(packed_model, [entry, entry])
    assert next(stream) is entry
    with pytest.raises(ValueError, match="Duplicate KPool"):
        next(stream)
