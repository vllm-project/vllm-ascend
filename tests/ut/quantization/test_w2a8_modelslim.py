# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run production ModelSlim decisions and FP8 scale conversion without an NPU."""
# ruff: noqa: F401, F811

import ast
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import regex as re
import torch

from tests.support.w2a8_block_scale_fixtures import block_scale_classes
from tests.support.w2a8_loading_fixtures import description, load_is_w2a8_quant, modules
from tests.ut.quantization.test_w2a8_loading import runtime_config

ROOT = Path(__file__).resolve().parents[3]


def methods_from_source(relative, class_name, names, scope, base="object"):
    source = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    cls.decorator_list = []
    cls.bases = [ast.Name(id=base, ctx=ast.Load())]
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), cls], type_ignores=[]
    )
    exec(compile(ast.fix_missing_locations(module), str(ROOT / relative), "exec"), scope)
    return scope[class_name]


def modelslim_config(metadata):
    scope = {"logger": Mock(), "is_w2a8_quant": load_is_w2a8_quant()}
    relative = "vllm_ascend/quantization/configs/modelslim_config.py"
    source = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    constants = {"_QFA_INT8_LAYER_QUANT_TYPE", "_QFA_INT8_LAYER_QUANT_TYPE_SUFFIX"}
    for node in source.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in constants:
                scope[target.id] = ast.literal_eval(node.value)
    cls = methods_from_source(
        relative,
        "AscendModelSlimConfig",
        {
            "quant_description",
            "_scan_qfa_int8_quant",
            "_update_quant_description",
            "enable_qfa_int8_quant",
            "_apply_extra_quant_adaptations",
            "apply_vllm_mapper",
        },
        scope,
    )
    config = cls()
    config.quant_description = metadata.copy()
    config._mapper_applied = False
    config._add_kvcache_quant_metadata = Mock()
    config._apply_extra_quant_adaptations()
    return config


def test_modelslim_aliases_preserve_raw_experts_and_global_format():
    metadata = description()
    metadata.update({"layers.0.attn.wkv.weight": "W8A8_FP8", "layers.0.ffn.shared_experts.w1.weight": "W8A8_FP8"})
    config = modelslim_config(metadata)
    expert_keys = {name: value for name, value in metadata.items() if ".experts." in name}
    assert {name: value for name, value in config.quant_description.items() if ".experts." in name} == expert_keys
    assert config.quant_description["model.layers.0.self_attn.wkv.weight"] == "W8A8_FP8"
    assert config.quant_description["model.layers.0.mlp.shared_experts.gate_proj.weight"] == "W8A8_FP8"
    mapper = NS(apply_dict=lambda data: {"mapped." + key: value for key, value in data.items()})
    config.apply_vllm_mapper(mapper)
    assert all(config.quant_description[name] == value for name, value in expert_keys.items())
    assert config.quant_description["model_quant_type"] == "W2A8"
    assert config.quant_description["group_size"] == 128
    assert "mapped.model_quant_type" not in config.quant_description
    before = config.quant_description.copy()
    config.apply_vllm_mapper(mapper)
    assert config.quant_description == before


def test_modelslim_derived_qfa_state_tracks_aliases_mapping_and_assignment():
    metadata = description()
    metadata["layers.0.attn.quant_type"] = "QK_INT8_DYNAMIC_V_INT8"
    config = modelslim_config(metadata)
    assert config.enable_qfa_int8_quant
    assert config.quant_description["model.layers.0.self_attn.quant_type"] == "QK_INT8_DYNAMIC_V_INT8"

    mapper = NS(apply_dict=lambda data: {key: value for key, value in data.items() if not key.endswith(".quant_type")})
    config.apply_vllm_mapper(mapper)
    assert not config.enable_qfa_int8_quant
    assert config.quant_description["model_quant_type"] == "W2A8"

    config._update_quant_description({"model.layers.1.self_attn.quant_type": "QK_INT8_DYNAMIC_V_INT8"})
    assert config.enable_qfa_int8_quant
    config.quant_description = description()
    assert not config.enable_qfa_int8_quant


def test_metadata_layer_specs_survive_framework_mapper(modules):
    config = modelslim_config(description())
    hf = NS(n_routed_experts=4, num_hidden_layers=1, hidden_size=128, moe_intermediate_size=64)
    before = modules.method.build_w2a8_layer_spec(config.quant_description, 0, hf)
    config.apply_vllm_mapper(NS(apply_dict=lambda data: {"model." + key: value for key, value in data.items()}))
    assert modules.method.build_w2a8_layer_spec(config.quant_description, 0, hf) == before


def ds_linear_method(quantization, checkpoint_group):
    config = NS(model_config=NS(hf_config=NS(o_lora_rank=64)), quant_config=NS(get_name=lambda: quantization))

    class Parent:
        def __init__(self):
            self.group_size = checkpoint_group

        def get_pergroup_param(self, input_size, output_size, params_dtype, layer_type):
            return {
                "weight_scale": torch.empty(
                    output_size, (input_size + self.group_size - 1) // self.group_size, dtype=torch.uint8
                )
            }

        def validate_weight_shapes(self, *_):
            pass

        def get_weight(self, input_size, output_size, params_dtype):
            return {"weight": torch.empty(output_size, input_size, dtype=torch.float8_e4m3fn)}

        def get_pertensor_param(self, *_args, **_kwargs):
            return {}

        def get_perchannel_param(self, *_args, **_kwargs):
            return {}

    scope = {
        "torch": torch,
        "Parent": Parent,
        "get_current_vllm_config": lambda: config,
        "ASCEND_QUANTIZATION_METHOD": "ascend",
        "cdiv": lambda a, b: (a + b - 1) // b,
    }
    return methods_from_source(
        "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py",
        "AscendW8A8MXFP8DSDynamicLinearMethod",
        {"__init__", "get_pergroup_param", "process_weights_after_loading"},
        scope,
        "Parent",
    )


@pytest.mark.parametrize("quantization", ["ascend", "fp8"])
@pytest.mark.parametrize(
    "prefix", ["model.layers.0.self_attn.wkv", "model.layers.0.self_attn.wo_a", "model.layers.0.self_attn.wo_b"]
)
def test_block128_scale_expansion_is_lossless_and_independent_of_modelslim_group(quantization, prefix):
    scheme = ds_linear_method(quantization, 128)([128, 128])
    assert scheme.group_size == 32
    params = scheme.get_pergroup_param(256, 128, torch.bfloat16)
    assert params["_block_quant_scale"] == [128, 128]
    exponents = torch.tensor([[126, 129]], dtype=torch.uint8)
    source = exponents.view(torch.float8_e8m0fnu) if quantization == "ascend" else torch.tensor([[0.5, 4.0]])
    params["weight_scale"].copy_(source)
    layer = NS(
        prefix=prefix,
        weight=torch.nn.Parameter(torch.zeros(128, 256, dtype=torch.float8_e4m3fn), requires_grad=False),
        weight_scale=torch.nn.Parameter(params["weight_scale"], requires_grad=False),
    )
    scheme.process_weights_after_loading(layer)
    expected = exponents.repeat_interleave(4, 1).repeat_interleave(128, 0).reshape(128, 4, 2).transpose(0, 1)
    if prefix.endswith("wo_a"):
        expected = expected.transpose(0, 1).reshape(2, 64, 4, 2).transpose(1, 2).contiguous()
    assert torch.equal(layer.weight_scale, expected)
    assert layer.weight_scale.dtype == torch.uint8


def test_existing_modelslim_mxfp8_per_row_layout_is_unchanged():
    scheme = ds_linear_method("ascend", 32)()
    params = scheme.get_pergroup_param(256, 128, torch.bfloat16)
    assert params["weight_scale"].shape == (128, 8)
    assert params["weight_scale"].dtype == torch.uint8
    assert "_block_quant_scale" not in params


@pytest.mark.parametrize("quantization", ["deepseek_v4_fp8", "ascend"])
@pytest.mark.parametrize("tp_size", [1, 2, 4])
@pytest.mark.parametrize("layout", ["column", "row", "merged_split", "merged_fused"])
def test_block128_real_parameter_loaders_preserve_each_tp_shard(monkeypatch, quantization, tp_size, layout):
    """Exercise the adapter, actual vLLM TP loaders and the final kernel layout."""
    upstream = block_scale_classes(monkeypatch)
    scheme = ds_linear_method(quantization, 128)([128, 128])
    adapter_path = "vllm_ascend/quantization/method_adapters.py"
    scope = {
        "torch": torch,
        "RowParallelLinear": upstream.RowParallelLinear,
        "BlockQuantScaleParameter": upstream.BlockQuantScaleParameter,
        "PerTensorScaleParameter": upstream.PerTensorScaleParameter,
        "set_weight_attrs": lambda param, attrs: [setattr(param, key, value) for key, value in attrs.items()],
    }
    tree = ast.parse((ROOT / adapter_path).read_text(encoding="utf-8"))
    selected = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_forwardable_weight_attrs"
        or isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "_VLLM_PARAMETER_CTOR_ATTRS" for target in node.targets)
    ]
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(ROOT / adapter_path), "exec"), scope)
    adapter = methods_from_source(adapter_path, "AscendLinearMethod", {"__init__", "create_weights"}, scope)(scheme)
    merged = layout.startswith("merged")
    global_rows, global_columns = 1024 if merged else 512, 512
    exponents = torch.arange(global_rows // 128 * global_columns // 128, dtype=torch.uint8).reshape(-1, 4) + 110
    source = (
        exponents.view(torch.float8_e8m0fnu)
        if quantization == "ascend"
        else torch.pow(2.0, exponents.to(torch.float32) - 127)
    )
    observed = []
    for rank in range(tp_size):
        if merged:
            layer = upstream.MergedColumnParallelLinear()
            layer.output_sizes = [512, 512]
            layer.shard_ids = (0, 1)
            layer.loaded_shard_ids = {}
            layer.padding_size = 0
        else:
            layer = (upstream.RowParallelLinear if layout == "row" else upstream.ColumnParallelLinear)()
        layer.tp_size, layer.tp_rank = tp_size, rank
        layer.prefix = "model.layers.0.mlp.shared_experts.gate_up_proj" if merged else "model.layers.0.self_attn.wq_b"
        local_rows = global_rows if layout == "row" else global_rows // tp_size
        local_columns = global_columns // tp_size if layout == "row" else global_columns
        adapter.create_weights(
            layer,
            local_columns,
            [local_rows // 2] * 2 if merged else [local_rows],
            global_columns,
            global_rows,
            torch.bfloat16,
            weight_loader=Mock(side_effect=AssertionError("Block scales must use the v2 loader")),
        )
        param = layer.weight_scale
        assert isinstance(param, upstream.BlockQuantScaleParameter)
        assert param.tp_rank == rank and param.tp_size == tp_size
        assert param.dtype == (torch.float8_e8m0fnu if quantization == "ascend" else torch.float32)
        if layout == "merged_split":
            for shard_id, shard in enumerate(source.chunk(2)):
                param.weight_loader(param, shard, shard_id)
        else:
            param.weight_loader(param, source)
        if merged:
            expected = torch.cat([shard.chunk(tp_size)[rank] for shard in exponents.chunk(2)])
        else:
            expected = exponents.chunk(tp_size, dim=1 if layout == "row" else 0)[rank]
        actual = param.view(torch.uint8) if quantization == "ascend" else ((param.view(torch.int32) >> 23) & 255)
        assert torch.equal(actual, expected)
        observed.append(actual.clone())
        scheme.process_weights_after_loading(layer)
        expanded = expected.repeat_interleave(128, 0).repeat_interleave(4, 1)
        expected_kernel_layout = expanded.reshape(local_rows, local_columns // 64, 2).transpose(0, 1)
        assert torch.equal(layer.weight_scale, expected_kernel_layout)
    # Each rank saw its own source block range; collecting all shards recovers
    # the original exponents, including separate gate/up halves for merged MLPs.
    recovered = (
        torch.cat([torch.cat([rank.chunk(2)[half] for rank in observed]) for half in (0, 1)])
        if merged
        else torch.cat(observed, dim=1 if layout == "row" else 0)
    )
    assert torch.equal(recovered, exponents)


def test_modelslim_selects_native_mixed_experts_and_block_linear(modules):
    config = runtime_config()
    config.model_config.hf_config.__dict__.update(
        model_type="deepseek_v4", n_routed_experts=4, num_hidden_layers=1, hidden_size=128, moe_intermediate_size=64
    )
    config.parallel_config.data_parallel_size = 1
    linear = type("Linear", (torch.nn.Module,), {})
    modules.stub(
        "vllm_ascend.quantization.method_adapters",
        AscendLinearMethod=lambda scheme: NS(quant_method=scheme),
        AscendFusedMoEMethod=lambda scheme, _: NS(quant_method=scheme),
        AscendEmbeddingMethod=object,
        AscendKVCacheMethod=object,
    )
    fp8_factory = Mock(return_value=object())
    scope = {
        "__package__": "vllm_ascend.quantization.configs",
        "re": re,
        "logger": Mock(),
        "get_current_vllm_config": lambda: config,
        "LinearBase": linear,
        "AttentionLayerBase": type("Attention", (), {}),
        "VocabParallelEmbedding": type("Embedding", (), {}),
        "is_fused_moe_layer": lambda layer: hasattr(layer, "moe_config"),
        "is_w2a8_quant": load_is_w2a8_quant(),
        "get_scheme_class": lambda kind, _: modules.method.AscendW2A8FusedMoEMethod if kind == "W2A8" else fp8_factory,
        "FP8_METHOD": "fp8",
        "create_scheme_for_layer": Mock(return_value="legacy"),
    }
    source = ast.parse((ROOT / "vllm_ascend/quantization/configs/modelslim_config.py").read_text(encoding="utf-8"))
    helpers = [
        node
        for node in source.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {
            "get_quant_type_for_layer",
            "_find_quant_description_key",
            "_resolve_fused_packed_shard_keys",
            "_is_missing_v_shard",
        }
    ]
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(
                    body=[
                        ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                        *helpers,
                    ],
                    type_ignores=[],
                )
            ),
            "modelslim_lookup",
            "exec",
        ),
        scope,
    )
    cls = methods_from_source(
        "vllm_ascend/quantization/configs/modelslim_config.py", "AscendModelSlimConfig", {"get_quant_method"}, scope
    )
    owner = cls()
    metadata = description()
    metadata.update(
        {
            "layers.0.attn.wkv.weight": "W8A8_FP8",
            "layers.0.ffn.shared_experts.w1.weight": "W8A8_FP8",
            "layers.0.ffn.shared_experts.w3.weight": "W8A8_FP8",
        }
    )
    owner.quant_description = modelslim_config(metadata).quant_description
    owner.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    owner._update_packed_modules_mapping = Mock()
    owner.quant_prefix_mapper = lambda _, prefix: prefix
    expert = NS(moe_config=NS(num_logical_experts=4), expert_map_manager=NS(expert_map=None))
    result = owner.get_quant_method(expert, "model.layers.0.mlp.experts.routed_experts")
    assert isinstance(result.quant_method, modules.method.AscendW2A8FusedMoEMethod)
    assert result.quant_method.layer_spec.quant_types["down"][1] == "mxfp4"
    owner._update_packed_modules_mapping.assert_not_called()
    for prefix in ("model.layers.0.self_attn.wkv", "model.layers.0.mlp.shared_experts.gate_up_proj"):
        owner.get_quant_method(linear(), prefix)
        fp8_factory.assert_called_with([128, 128])
    owner.quant_description["model.layers.0.self_attn.wkv.weight"] = "W8A8_MXFP8"
    assert owner.get_quant_method(linear(), "model.layers.0.self_attn.wkv").quant_method == "legacy"
    scope["create_scheme_for_layer"].assert_called_with("W8A8_MXFP8", "model.layers.0.self_attn.wkv", "ds_linear")
