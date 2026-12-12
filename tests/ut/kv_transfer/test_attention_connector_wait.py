# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock


def test_connector_wait_dispatches_layer_load():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/utils.py"
    functions = [
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "wait_for_kv_layer_from_connector"
    ]
    connector = SimpleNamespace(has_connector_metadata=lambda: True, wait_for_layer_load=Mock())
    scope = {
        "has_kv_transfer_group": lambda: True,
        "is_v1_kv_transfer_group": lambda: True,
        "get_kv_transfer_group": lambda: connector,
        "get_forward_context": lambda: SimpleNamespace(attn_metadata={}, no_compile_layers={}),
        "_kv_layer_transfer_connectors": lambda *_args: (connector,),
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    scope["wait_for_kv_layer_from_connector"]("model.layers.0.attn")
    connector.wait_for_layer_load.assert_called_once_with("model.layers.0.attn")


def test_early_tail_save_routes_to_nested_connector():
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/attention/utils.py"
    function = next(
        node
        for node in ast.parse(source.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "submit_early_tail_save"
    )
    child = SimpleNamespace(submit_early_tail_save=Mock())
    connector = SimpleNamespace(sub_connectors=[SimpleNamespace(sub_connectors=[child])])
    scope = {
        "Any": Any,
        "has_kv_transfer_group": lambda: True,
        "is_v1_kv_transfer_group": lambda: True,
        "get_kv_transfer_group": lambda: connector,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), scope)
    scope["submit_early_tail_save"]()
    child.submit_early_tail_save.assert_called_once_with()
