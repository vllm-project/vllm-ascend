# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops.gbsa import generic_block_sparse_attention


@pytest.fixture(autouse=True)
def cann_python_boundary(monkeypatch):
    # Do not import/JIT-compile CANN's unrelated backward extension in CPU UT.
    module = ModuleType("cann_ops_transformer.ops.attention.generic_block_sparse_attention")
    monkeypatch.setattr(
        module,
        "generic_block_sparse_attention",
        Mock(side_effect=AssertionError("out path used allocating fallback")),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize("tokens", [1, 32, 128])
def test_qsa_gbsa_writes_caller_output(monkeypatch, tokens):
    q = torch.randn(tokens, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(2, 128, 1, 128, dtype=q.dtype)
    out = torch.empty_like(q)
    indices = torch.zeros(1, tokens, 1, dtype=torch.int32)
    counts = torch.ones(1, tokens, dtype=torch.int32)
    metadata = torch.zeros(1024, dtype=torch.int32)

    def write(*args, **kwargs):
        assert args[6] is out and kwargs["metadata"] is metadata
        out.fill_(3)
        return torch.empty(0, dtype=torch.float32)

    kernel = Mock(side_effect=write)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_generic_block_sparse_attention_out", kernel, raising=False)
    result, lse = generic_block_sparse_attention(
        q,
        k,
        k,
        indices,
        counts,
        [1, 4],
        metadata=metadata,
        softmax_precision=0,
        out=out,
    )
    assert result is out
    assert lse.numel() == 0
    torch.testing.assert_close(result, torch.full_like(result, 3))
    kernel.assert_called_once()


def test_gbsa_native_out_contract_requires_contiguous_buffer():
    # Validation moved to the native out binding. CPU boundary tests above do
    # not execute a PrivateUse1 kernel; separately guard its actual check.
    source = (Path(__file__).resolve().parents[3] / "csrc/torch_binding.cpp").read_text()
    start = source.index("at::Tensor npu_generic_block_sparse_attention_out(")
    binding = source[start : source.index("\n}\n", start)]
    assert "TORCH_CHECK(attention_out.is_contiguous()," in binding
    assert "attention_out must be contiguous" in binding
