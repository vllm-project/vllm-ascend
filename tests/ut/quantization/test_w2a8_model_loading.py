# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the production DeepSeek load_weights method with standard expert mappings."""
# ruff: noqa: F401, F811

import ast
import typing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import regex as re
import torch

from tests.support.w2a8_loading_fixtures import (
    checkpoint_field,
    checkpoint_layer_spec,
    checkpoint_parameters,
    load_is_w2a8_quant,
    modules,
)

MODEL = Path(__file__).resolve().parents[3] / "vllm_ascend/models/deepseek_v4/model.py"


class Mapper:
    """CPU stand-in for WeightsMapper; rules are taken from the actual model."""

    def __init__(self, orig_to_new_regex, orig_to_new_substr, orig_to_new_prefix, orig_to_new_suffix):
        self.regex = orig_to_new_regex
        self.substr = orig_to_new_substr
        self.prefix = orig_to_new_prefix
        self.suffix = orig_to_new_suffix

    def _map_name(self, name):
        for old, new in self.regex.items():
            name = old.sub(new, name)
        for old, new in self.substr.items():
            name = name.replace(old, new)
        for old, new in self.prefix.items():
            if name.startswith(old):
                name = new + name[len(old) :]
        for old, new in self.suffix.items():
            if name.endswith(old):
                name = name[: -len(old)] + new
        return name


def owner_class():
    tree = ast.parse(MODEL.read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendDeepseekV4ForCausalLM"
    )
    cls.bases = [
        ast.Attribute(
            value=ast.Attribute(value=ast.Name(id="torch", ctx=ast.Load()), attr="nn", ctx=ast.Load()),
            attr="Module",
            ctx=ast.Load(),
        )
    ]
    cls.body = [
        node
        for node in cls.body
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "load_weights"
            or isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "hf_to_vllm_mapper" for target in node.targets)
        )
    ]
    skip_mtp = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "get_spec_layer_idx_from_weight_name"
    )

    def expert_mapping(model, **kwargs):
        return [
            (
                f"model.layers.0.mlp.experts.{fused}_",
                f"model.layers.0.mlp.experts.{expert}.{projection}.",
                expert,
                shard,
            )
            for expert in range(kwargs["num_experts"])
            for projection, fused, shard in (
                ("gate_proj", "w13", "w1"),
                ("up_proj", "w13", "w3"),
                ("down_proj", "w2", "w2"),
            )
        ]

    scope = dict(
        torch=torch,
        re=re,
        typing=typing,
        Callable=typing.Callable,
        WeightsMapper=Mapper,
        is_w2a8_quant=load_is_w2a8_quant(),
        get_ascend_config=lambda: NS(mix_placement=False),
        rocm_aiter_ops=NS(is_fusion_moe_shared_experts_enabled=lambda: False),
        fused_moe_make_expert_params_mapping=expert_mapping,
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
        is_pp_missing_parameter=lambda *_: False,
        maybe_remap_kv_scale_name=lambda name, _: name,
        default_weight_loader=lambda param, value: param.data.copy_(value),
    )
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), skip_mtp, cls],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(MODEL), "exec"), scope)
    return scope[cls.name]


@pytest.mark.parametrize("world,rank", [(1, 0), (2, 0), (2, 1), (4, 2)])
def test_standard_loader_routes_split_fields_and_skips_nonlocal_precision(modules, world, rank):
    spec = checkpoint_layer_spec(modules)
    config = NS(num_logical_experts=4, num_local_experts=4 // world, ep_size=world, ep_rank=rank)
    scheme, experts = checkpoint_parameters(modules, spec, config)
    owner = owner_class()()
    owner.config = NS(n_routed_experts=4, n_shared_experts=1, num_attention_heads=1)
    owner.quant_config = NS(quant_description={"model_quant_type": "W2A8"})
    owner.num_redundant_experts = 0
    owner.model = torch.nn.Module()
    decoder = torch.nn.Module()
    decoder.mlp = torch.nn.Module()
    decoder.mlp.experts = experts
    decoder.mlp.gate = torch.nn.Module()
    decoder.mlp.gate.register_parameter(
        "tid2eid", torch.nn.Parameter(torch.empty(2, 2, dtype=torch.int64), requires_grad=False)
    )
    owner.model.layers = torch.nn.ModuleList([decoder])
    tensors = []
    for expert in spec.expert_ids:
        for shard, kind in (("w1", "gate_up"), ("w3", "gate_up"), ("w2", "down")):
            projection_spec = spec.specs[kind]
            if kind == "gate_up":
                projection_spec = replace(projection_spec, rows=projection_spec.rows // 2)
            quant = spec.quant_types[kind][expert]
            for field in modules.method.projection_fields(projection_spec, quant):
                key = f"layers.0.ffn.experts.{expert}.{shard}.{'scale' if field == 'weight_scale' else field}"
                tensors.append((key, checkpoint_field(modules, projection_spec, quant, field, expert, shard)))
    tensors.extend(
        [("mtp.0.some_unused.weight", torch.zeros(1)), ("layers.0.ffn.gate.tid2eid", torch.arange(4).reshape(2, 2))]
    )
    loaded = owner.load_weights(iter(reversed(tensors)))
    scheme.validate_loaded()
    # Upstream also reports skipped remote expert names. Every allocated
    # local parameter must be reported; completeness is checked per shard.
    assert set(dict(owner.named_parameters())).issubset(loaded)
    assert torch.equal(decoder.mlp.gate.tid2eid, torch.arange(4).reshape(2, 2))
