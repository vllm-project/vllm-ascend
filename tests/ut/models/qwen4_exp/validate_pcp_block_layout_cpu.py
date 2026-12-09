# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run isolated PCP layout reference tests without importing vLLM or NPU code.

Requires CPU PyTorch, pytest, and pydantic. This checks production Python bodies
with reference collectives, not Linux/vLLM integration or NPU correctness.
Run in a separate process: this runner installs temporary import stubs.
"""

import ast
import sys
from abc import ABC, abstractmethod
from contextvars import ContextVar
from enum import Enum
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
        "vllm_ascend.ops.fused_moe",
        "vllm_ascend.ops.fused_moe.dataclass",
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
    sys.modules["vllm.distributed"].get_tp_group = lambda: None
    # These TP helpers only transport/shard rows. Use reference collectives in
    # the isolated runner; real HCCL coverage uses the production wrappers.
    module = ModuleType("vllm_ascend.models.common.ops.sequence_parallel")
    module.sp_all_gather = lambda x: sys.modules["vllm.distributed"].get_tp_group().all_gather(x, dim=0)

    def shard(x):
        group = sys.modules["vllm.distributed"].get_tp_group()
        padding = -x.shape[0] % group.world_size
        return torch.nn.functional.pad(x, (0, 0, 0, padding)).chunk(group.world_size)[group.rank_in_group].clone()

    module.sp_shard = shard
    sys.modules[module.__name__] = module
    sys.modules["vllm.forward_context"].get_forward_context = lambda: None
    sys.modules["vllm.forward_context"].is_forward_context_available = lambda: True
    sys.modules["vllm.utils.torch_utils"].direct_register_custom_op = _register_op
    module = ModuleType("vllm_ascend.ops.triton.recurrent_pcp")

    def index_mask(value, indices, valid):
        if value.shape[0] == 0:
            return value.new_zeros((indices.numel(), value.shape[1]))
        return value[indices.masked_fill(~valid, 0)].masked_fill(~valid[:, None], 0)

    module.pcp_scatter = index_mask
    module.pcp_index_mask = index_mask
    sys.modules[module.__name__] = module
    module = ModuleType("vllm_ascend.ascend_forward_context")
    sys.modules[module.__name__] = module
    module.Any, module.Enum = Any, Enum
    module.get_forward_context = lambda: sys.modules["vllm.forward_context"].get_forward_context()
    module._MOE_LAYER_NAME = ContextVar("isolated_moe_layer", default=None)
    source = root / "vllm_ascend/ascend_forward_context.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name in ("MoECommType", "_ExtraForwardContextProxy")
    ]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), module.__dict__)
    module._EXTRA_CTX = module._ExtraForwardContextProxy()


def _load_moe_prepare(root):
    from vllm_ascend.ascend_forward_context import _EXTRA_CTX
    from vllm_ascend.ops.fused_moe.dataclass.prepare_finalize import MoEPrepareOutput
    from vllm_ascend.ops.recurrent_pcp_context import is_pcp_block_replicated

    module = ModuleType("vllm_ascend.ops.fused_moe.prepare_finalize")
    module.torch, module.nn = torch, torch.nn
    module.ABC, module.abstractmethod = ABC, abstractmethod
    module._EXTRA_CTX = _EXTRA_CTX
    module.MoEPrepareOutput = MoEPrepareOutput
    module.is_pcp_block_replicated = is_pcp_block_replicated
    module.QuantType = SimpleNamespace(NONE=0, W8A8=1, W8A8MXFP=2, W4A8MXFP=3, W4A4MXFP=4)
    module.get_dynamic_mx_quant_scale_alg = lambda: None
    module.get_pcp_group = lambda: None
    module.get_tp_group = lambda: None
    module.get_dp_group = lambda: None
    module.get_tensor_model_parallel_world_size = lambda: 1
    module.get_tensor_model_parallel_rank = lambda: 0
    module.torch_npu = SimpleNamespace()
    source = root / "vllm_ascend/ops/fused_moe/prepare_finalize.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef)
        and n.name
        in (
            "PrepareAndFinalize",
            "PrepareAndFinalizeWithAll2All",
            "PrepareAndFinalizeWithMC2",
            "PrepareAndFinalizeWithAllGather",
        )
    ]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *nodes], type_ignores=[])), str(source), "exec"),
        module.__dict__,
    )
    sys.modules[module.__name__] = module


def _load_forward(root):
    module = ModuleType("vllm_ascend.attention.gdn")
    module.torch = torch
    module.get_forward_context = lambda: sys.modules["vllm.forward_context"].get_forward_context()
    module.rearrange = lambda value, pattern: value.flatten(1)
    path = root / "vllm_ascend/attention/gdn.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendGatedDeltaNetAttention")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    exec(compile(ast.Module(body=[forward], type_ignores=[]), str(path), "exec"), module.__dict__)
    module.AscendGatedDeltaNetAttention = type("AscendGatedDeltaNetAttention", (), {"forward": module.forward})
    sys.modules[module.__name__] = module
    torch.ops.vllm.qwen_gdn_attention_core = lambda *args: None
    torch.ops.vllm.qwen_gdn_attention_core_norm_with_output = lambda *args: None
    torch.ops.vllm.qwen_gdn_packed_attention_core_norm_with_output = lambda *args: None
    torch.ops.vllm.qwen_gdn_packed_attention_core_norm_scatter_with_output = lambda *args: None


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
    _load_moe_prepare(root)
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
            str(root / "tests/ut/ops/test_pcp_block_moe.py"),
            *sys.argv[1:],
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
