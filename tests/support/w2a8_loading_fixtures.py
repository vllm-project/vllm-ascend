# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU fixtures for the ModelSlim mixed-expert checkpoint contract."""

import ast
import importlib.util
import sys
import types
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def load_is_w2a8_quant():
    """Load the production predicate without importing unrelated NPU utilities."""
    path = ROOT / "vllm_ascend/quantization/utils.py"
    source = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "is_w2a8_quant")
    scope = {"Mapping": Mapping}
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), function],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)
    return scope["is_w2a8_quant"]


@pytest.fixture
def modules(monkeypatch):
    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__path__ = []
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    package = stub("vllm_ascend.quantization.methods.w2a8")
    package.__path__ = [str(ROOT / "vllm_ascend/quantization/methods/w2a8")]
    stub("vllm_ascend.quantization.methods.base", AscendMoEScheme=object, QuantType=NS(W2A8=10))
    stub("vllm_ascend.quantization.methods.registry", register_scheme=lambda *_: lambda cls: cls)
    ctx = stub("vllm_ascend.ascend_forward_context", _EXTRA_CTX=NS(moe_comm_method=Mock()))
    builder = stub("vllm_ascend.ops.fused_moe.dataclass.fused_experts", build_fused_experts_input=Mock())
    ascend = NS(
        eplb_config=NS(),
        expert_offload_config=NS(enabled=False),
        ascend_compilation_config=NS(enable_static_kernel=False),
    )
    stub("vllm_ascend.ascend_config", get_ascend_config=lambda: ascend)

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    layout = load(
        "vllm_ascend.quantization.methods.w2a8.w2a8_layout", "vllm_ascend/quantization/methods/w2a8/w2a8_layout.py"
    )
    method = load("vllm_ascend.quantization.methods.w2a8.w2a8", "vllm_ascend/quantization/methods/w2a8/w2a8.py")
    return NS(method=method, layout=layout, ctx=ctx, builder=builder, stub=stub, load=load, ascend=ascend)


def description(count=4):
    result = {"model_quant_type": "W2A8", "group_size": 128, "version": "1.0.0", "hc_head_fn": "FLOAT"}
    for expert in range(count):
        for projection in ("w1", "w3", "w2"):
            w2 = expert % 4 < (1 if projection == "w2" else 2)
            fields = ("packed_indices", "codebooks", "out_dim_scale") if w2 else ("weight", "scale")
            for field in fields:
                result[f"layers.0.ffn.experts.{expert}.{projection}.{field}"] = "W2A8" if w2 else "W4A8_MXFP"
    return result


def checkpoint_layer_spec(modules, ids=(0, 1, 2, 3), hidden=128, intermediate=64):
    config = NS(n_routed_experts=len(ids), num_hidden_layers=1, hidden_size=hidden, moe_intermediate_size=intermediate)
    return modules.method.build_w2a8_layer_spec(description(len(ids)), 0, config)


def checkpoint_field(modules, spec, quant_type, field, expert=0, shard="w2"):
    dtype, shape = modules.method.projection_fields(spec, quant_type)[field]
    value = expert + (2 if shard == "w3" else 1)
    if field == "out_dim_scale":
        return torch.full(shape, float(value), dtype=torch.float32).view(torch.int32).to(torch.uint64)
    if dtype == torch.float8_e4m3fn:
        return torch.full(shape, float(value)).to(dtype)
    if dtype == torch.float8_e8m0fnu:
        return torch.full(shape, 127 + value % 3, dtype=torch.uint8).view(dtype)
    return torch.full(shape, value, dtype=dtype)


def checkpoint_parameters(modules, spec, moe_config=None, *, expert_map=None):
    if expert_map is None and moe_config is not None and moe_config.ep_size > 1:
        expert_map = torch.full((moe_config.num_logical_experts,), -1, dtype=torch.int32)
        count = moe_config.num_local_experts
        start = moe_config.ep_rank * count
        expert_map[start : start + count] = torch.arange(count, dtype=torch.int32)
    scheme = modules.method.AscendW2A8FusedMoEMethod(spec, moe_config=moe_config, expert_map=expert_map)
    count = len(spec.expert_ids) if moe_config is None else moe_config.num_local_experts
    tensors = scheme.get_weight(count, spec.specs["down"].columns, spec.specs["down"].rows, torch.bfloat16)
    layer = torch.nn.Module()
    layer.moe_config = moe_config or NS(num_local_experts=count, ep_size=1)
    layer.swiglu_limit = getattr(moe_config, "swiglu_limit", None)
    for name, tensor in tensors.items():
        param = torch.nn.Parameter(tensor, requires_grad=False)
        for key, value in scheme.get_weight_attrs(name).items():
            setattr(param, key, value)
        layer.register_parameter(name, param)
    return scheme, layer


def load_checkpoint_experts(modules, scheme, layer, *, omit=()):
    for expert in scheme.layer_spec.expert_ids:
        for shard, projection, kind in (("w1", "w13", "gate_up"), ("w3", "w13", "gate_up"), ("w2", "w2", "down")):
            spec = scheme.layer_spec.specs[kind]
            if projection == "w13":
                spec = replace(spec, rows=spec.rows // 2)
            quant_type = scheme.layer_spec.quant_types[kind][expert]
            for field in modules.method.projection_fields(spec, quant_type):
                if not scheme.is_local_expert(expert) or (expert, shard, field) in omit:
                    continue
                param = getattr(layer, f"{projection}_{field}")
                param.weight_loader(
                    param,
                    checkpoint_field(modules, spec, quant_type, field, expert, shard),
                    f"experts.{projection}_{field}",
                    shard,
                    expert,
                    True,
                )
