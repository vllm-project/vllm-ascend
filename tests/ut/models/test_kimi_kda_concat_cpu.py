# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test QKV and beta packing dispatch without importing the NPU model."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def pack_qkv_beta():
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/kimi_kda.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pack = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_pack_qkv_beta")
    ascend_ops = SimpleNamespace()
    runtime = SimpleNamespace(
        Tensor=torch.Tensor,
        bfloat16=torch.bfloat16,
        cat=torch.cat,
        ops=SimpleNamespace(_C_ascend=ascend_ops),
    )
    scope = {"torch": runtime}
    exec(compile(ast.Module(body=[pack], type_ignores=[]), str(path), "exec"), scope)
    return scope["_pack_qkv_beta"], ascend_ops


def test_supported_bf16_shape_uses_fused_op(pack_qkv_beta):
    pack, ops = pack_qkv_beta
    qkv = torch.zeros((384, 4608), dtype=torch.bfloat16)
    beta = torch.ones((384, 12), dtype=torch.bfloat16)
    packed = torch.empty((384, 4620), dtype=torch.bfloat16)
    ops.fast_concat_qkv_beta = Mock(return_value=packed)

    assert pack(qkv, beta) is packed
    ops.fast_concat_qkv_beta.assert_called_once_with(qkv, beta)


def test_missing_fused_op_uses_torch_cat(pack_qkv_beta):
    pack, _ = pack_qkv_beta
    qkv = torch.zeros((2, 32), dtype=torch.bfloat16)
    beta = torch.ones((2, 12), dtype=torch.bfloat16)

    assert torch.equal(pack(qkv, beta), torch.cat((qkv, beta), dim=-1))


@pytest.mark.parametrize(
    ("qkv_width", "beta_width", "dtype"),
    [
        (32, 12, torch.float32),
        (17, 12, torch.bfloat16),
        (32, 10, torch.bfloat16),
        (32, 13, torch.bfloat16),
        (7680, 12, torch.bfloat16),
    ],
)
def test_unsupported_inputs_use_torch_cat(pack_qkv_beta, qkv_width, beta_width, dtype):
    pack, ops = pack_qkv_beta
    qkv = torch.zeros((2, qkv_width), dtype=dtype)
    beta = torch.ones((2, beta_width), dtype=dtype)
    ops.fast_concat_qkv_beta = Mock()

    assert torch.equal(pack(qkv, beta), torch.cat((qkv, beta), dim=-1))
    ops.fast_concat_qkv_beta.assert_not_called()
