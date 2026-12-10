# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run actual upstream block-scale loaders on CPU without constructing a model.

The matching vLLM package must be installed in the CPU unit-test environment.
Tests read its actual parameter and linear loaders without downloading or
vendoring source. Only device/distributed setup and the final CPU copy are mocked.
"""

import ast
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


def upstream_sources():
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None:
        pytest.fail(
            "Block-scale loader tests require the matching vLLM package installed in the CPU test environment.",
            pytrace=False,
        )
    executor = Path(spec.origin).parent / "model_executor"
    parameter, linear = executor / "parameter.py", executor / "layers/linear.py"
    missing = [str(path) for path in (parameter, linear) if not path.is_file()]
    if missing:
        pytest.fail(
            f"Installed vLLM is missing source files required by block-scale loader tests: {missing}", pytrace=False
        )
    return parameter, linear


def execute(path, scope, selected):
    tree = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *selected],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), scope)


def block_scale_classes(monkeypatch):
    parameter_path, linear_path = upstream_sources()
    scope = {
        "torch": torch,
        "Parameter": torch.nn.Parameter,
        "TorchModule": torch.nn.Module,
        "get_tensor_model_parallel_rank": lambda: 0,
        "get_tensor_model_parallel_world_size": lambda: 1,
        "copy_weight_": lambda destination, source: destination.copy_(source),
    }
    platform = ModuleType("vllm.platforms")
    platform.current_platform = SimpleNamespace(use_sync_weight_loader=lambda: False)
    monkeypatch.setitem(sys.modules, "vllm.platforms", platform)
    parameter_names = {
        "BasevLLMParameter",
        "_ColumnvLLMParameter",
        "RowvLLMParameter",
        "ModelWeightParameter",
        "PackedColumnParameter",
        "PackedvLLMParameter",
        "PerTensorScaleParameter",
        "BlockQuantScaleParameter",
    }
    execute(
        parameter_path,
        scope,
        [
            node
            for node in ast.parse(parameter_path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.ClassDef) and node.name in parameter_names
        ],
    )
    methods = {
        "ColumnParallelLinear": {"weight_loader_v2"},
        "RowParallelLinear": {"weight_loader_v2"},
        "StackedColumnParallelLinear": {"validate_shard_id"},
        "MergedColumnParallelLinear": {
            "weight_loader_v2",
            "validate_shard_id",
            "_zero_output_padding",
            "_checkpoint_output_sizes",
            "_load_fused_module_from_checkpoint",
        },
    }
    selected = []
    for node in ast.parse(linear_path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == "adjust_block_scale_shard":
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in methods:
            base = "StackedColumnParallelLinear" if node.name == "MergedColumnParallelLinear" else "TorchModule"
            node.bases = [ast.Name(id=base, ctx=ast.Load())]
            node.decorator_list = []
            node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods[node.name]]
            selected.append(node)
    execute(linear_path, scope, selected)
    return SimpleNamespace(**scope)
