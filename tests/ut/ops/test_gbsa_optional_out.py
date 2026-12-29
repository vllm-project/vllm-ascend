# SPDX-License-Identifier: Apache-2.0
"""An installed native superset must not imply a newer Python GBSA ABI."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ops.gbsa import GBSAQuantMode
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
    MXFP8_HEAD_DIM,
    resolve_qsa_kv_layout,
)


@pytest.mark.parametrize("python_out", [False, True])
@pytest.mark.parametrize("native_out", [False, True])
def test_gbsa_optional_output_abi(python_out, native_out):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/gbsa.py"
    module = ast.parse(source.read_text())
    module.body = [node for node in module.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    calls = []

    def legacy(query, *args, **kwargs):
        assert "out" not in kwargs
        calls.append("legacy")
        return torch.full_like(query, 7), None

    def modern(query, *args, out=None, **kwargs):
        calls.append("out" if out is not None else "allocated")
        result = torch.full_like(query, 7) if out is None else out.fill_(7)
        return result, None

    class TorchProxy:
        ops = SimpleNamespace(
            _C_ascend=SimpleNamespace(**({"npu_generic_block_sparse_attention_out": True} if native_out else {}))
        )

        def __getattr__(self, name):
            return getattr(torch, name)

    namespace = {
        "torch": TorchProxy(),
        "use_qwen4_compatibility_backend": lambda: True,
        "GBSA_COMPRESS_RATIO": GBSA_COMPRESS_RATIO,
        "GBSA_PAGE_SIZE": GBSA_PAGE_SIZE,
        "GBSA_RESIDUAL_TOKENS": GBSA_RESIDUAL_TOKENS,
        "MXFP8_HEAD_DIM": MXFP8_HEAD_DIM,
        "GBSAQuantMode": GBSAQuantMode,
        "resolve_qsa_kv_layout": resolve_qsa_kv_layout,
        "generic_block_sparse_attention": modern if python_out else legacy,
        "generic_block_sparse_attention_metadata": lambda *args, **kwargs: torch.empty(0),
        "prepare_qsa_gbsa_inputs": lambda *args, used_q_out=None, saved_row_lengths=False: (
            None,
            None,
            None,
            None,
            None,
        ),
    }
    exec(compile(module, str(source), "exec"), namespace)
    query = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
    cache = torch.zeros((1, 128, 1, 128), dtype=query.dtype)
    output = torch.empty_like(query)
    result = namespace["qsa_gbsa_attention"](
        query,
        cache,
        cache,
        torch.zeros((1, 4), dtype=torch.int32),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64),
        torch.ones(1, dtype=torch.int32),
        output,
    )
    assert result is output
    assert torch.equal(output, torch.full_like(output, 7))
    assert calls == (["out"] if python_out and native_out else ["allocated"] if python_out else ["legacy"])


@pytest.mark.parametrize("python_out", [False, True])
@pytest.mark.parametrize("native_out", [False, True])
def test_union_gbsa_optional_output_abi(python_out, native_out):
    source = Path(__file__).resolve().parents[3] / "vllm_ascend/models/qwen4_exp/gbsa_union.py"
    module = ast.parse(source.read_text())
    module.body = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in {"_run_union_gbsa", "_build_union_gbsa_kwargs"}
    ]
    calls = []

    def legacy(query, *args, **kwargs):
        assert "out" not in kwargs
        calls.append("legacy")
        return torch.full_like(query, 7), None

    def modern(query, *args, out=None, **kwargs):
        calls.append("out" if out is not None else "allocated")
        return (out.fill_(7) if out is not None else torch.full_like(query, 7)), None

    class TorchProxy:
        ops = SimpleNamespace(
            _C_ascend=SimpleNamespace(**({"npu_generic_block_sparse_attention_out": True} if native_out else {}))
        )

        def __getattr__(self, name):
            return getattr(torch, name)

    namespace = {
        "torch": TorchProxy(),
        "ModuleType": object,
        "UNION_SIZE": 8,
        "BLOCK_Y": 4,
        "GBSA_PAGE_SIZE": GBSA_PAGE_SIZE,
        "resolve_qsa_kv_layout": resolve_qsa_kv_layout,
    }
    exec(compile(module, str(source), "exec"), namespace)
    query = torch.zeros((1, 2, 128), dtype=torch.bfloat16)
    cache = torch.zeros((1, 128, 1, 128), dtype=query.dtype)
    output = torch.empty_like(query)
    ops = SimpleNamespace(
        generic_block_sparse_attention=modern if python_out else legacy,
        generic_block_sparse_attention_metadata=lambda *args, **kwargs: torch.empty(0),
    )
    result = namespace["_run_union_gbsa"](
        ops,
        query,
        cache,
        cache,
        (torch.zeros((1, 1)),) * 3,
        torch.arange(2),
        torch.ones(1),
        torch.zeros((1, 1)),
        output,
        max_query_length=1,
    )
    assert result is output
    assert torch.equal(output, torch.full_like(output, 7))
    assert calls == (["out"] if python_out and native_out else ["allocated"] if python_out else ["legacy"])
