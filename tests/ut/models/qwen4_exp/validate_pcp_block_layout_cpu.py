# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run isolated PCP layout reference tests without importing vLLM or NPU code.

Requires CPU PyTorch, pytest, and pydantic. This checks production Python bodies
with reference collectives, not Linux/vLLM integration or NPU correctness.
Run in a separate process: this runner installs temporary import stubs.
"""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch


def _register_op(op_name, op_func, mutates_args, fake_impl):
    op = torch.library.custom_op("vllm::" + op_name, op_func, mutates_args=mutates_args)
    op.register_fake(fake_impl)


def _prepare_imports(root):
    for name in (
        "vllm_ascend",
        "vllm_ascend.models",
        "vllm_ascend.models.qwen4_exp",
        "vllm_ascend.ops",
        "vllm_ascend.attention",
    ):
        module = ModuleType(name)
        module.__path__ = [str(root.joinpath(*name.split(".")))]
        sys.modules[name] = module
    for name in ("vllm", "vllm.distributed", "vllm.forward_context", "vllm.utils", "vllm.utils.torch_utils"):
        module = ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    sys.modules["vllm.distributed"].get_pcp_group = lambda: None
    sys.modules["vllm.forward_context"].get_forward_context = lambda: None
    sys.modules["vllm.utils.torch_utils"].direct_register_custom_op = _register_op


def _load_forward(root):
    module = ModuleType("vllm_ascend.attention.gdn")
    module.torch = torch
    module.supports_gdn_prepare = lambda *args: False
    module.rearrange = lambda value, pattern: value.flatten(1)
    path = root / "vllm_ascend/attention/gdn.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGatedDeltaNetAttention")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(path), "exec"), module.__dict__)
    module.AscendGatedDeltaNetAttention = type("AscendGatedDeltaNetAttention", (), {"forward": module.forward})
    sys.modules[module.__name__] = module
    torch.ops.vllm.qwen_gdn_attention_core = lambda *args: None


def _check_config(root):
    # Load the real typed sub-config without AscendConfig's platform imports.
    namespace = {}
    config_path = root / "vllm_ascend/config_utils.py"
    exec(compile(config_path.read_text(encoding="utf-8"), str(config_path), "exec"), namespace)
    tree = ast.parse((root / "vllm_ascend/ascend_config.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RecurrentConfig")
    module = ModuleType("isolated_pcp_block_config")
    sys.modules[module.__name__] = module
    module.config = namespace["config"]
    module.Any, module.SimpleNamespace = Any, SimpleNamespace
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    body = ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[]))
    exec(compile(body, "<production-recurrent-config>", "exec"), module.__dict__)
    test_path = root / "tests/ut/test_ascend_config.py"
    tree = ast.parse(test_path.read_text(encoding="utf-8"))
    for name in ("test_recurrent_config_schema", "test_recurrent_config_runtime_constraints"):
        test = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module(body=[test], type_ignores=[]), str(test_path), "exec"), module.__dict__)
        getattr(module, name)()


def main():
    root = Path(__file__).resolve().parents[4]
    _prepare_imports(root)
    _load_forward(root)
    _check_config(root)
    print("Typed configuration checks passed. Running isolated CPU references; no NPU or vLLM integration.")
    return pytest.main(
        [
            "--noconftest",
            "-o",
            "addopts=",
            "-q",
            str(root / "tests/ut/models/qwen4_exp/test_pcp_block_layout.py"),
            str(root / "tests/ut/ops/test_gdn_pcp_block_layout.py"),
            *sys.argv[1:],
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
