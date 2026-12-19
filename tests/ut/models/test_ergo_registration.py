# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm import ModelRegistry

from vllm_ascend.models import register_model


def test_ergo_registry_import(monkeypatch):
    pytest.importorskip("vllm.models.ergo")
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    register_model()
    model_cls, arch = ModelRegistry.resolve_model_cls("ErgoForCausalLM", SimpleNamespace(model_impl="vllm"))
    assert arch == "ErgoForCausalLM"
    assert model_cls.__module__ == "vllm_ascend.models.ergo"


def test_ergo_attention_forward(monkeypatch):
    pytest.importorskip("vllm.models.ergo")
    from vllm_ascend.models.ergo import AscendErgoAttention, ErgoAttention

    def init_attention(self):
        torch.nn.Module.__init__(self)
        self.attn = Mock(return_value=torch.ones(1, 2))
        self.attn.kv_cache_update_bypass = True
        self.fuse_kv_insert = True

    monkeypatch.setattr(ErgoAttention, "__init__", init_attention)
    attention = AscendErgoAttention()
    assert not attention.fuse_kv_insert
    assert not attention.attn.kv_cache_update_bypass

    attention.head_dim = attention.q_size = attention.kv_size = 2
    attention.wqkv = Mock(return_value=(torch.arange(6, dtype=torch.bfloat16).reshape(1, 6), None))
    attention.wqkv.num_heads = attention.wqkv.num_kv_heads = 1
    attention.q_norm = attention.k_norm = torch.nn.Identity()
    attention.rotary_emb = None
    expected = torch.ones(1, 2)
    attention.wo = Mock(return_value=(expected, None))

    positions, x = torch.tensor([0]), torch.ones(1, 2, dtype=torch.bfloat16)
    assert attention(positions, x, False) is expected
    attention.attn.assert_called_once()
    with pytest.raises(NotImplementedError, match="sequence-parallel"):
        attention(positions, x, True)


def test_ergo_allreduce_residual_norm(monkeypatch):
    pytest.importorskip("vllm.models.ergo")
    allreduce_norm = pytest.importorskip("vllm.models.ergo.nvidia.ops.allreduce_norm")
    from vllm_ascend.models.ergo import _residual_norm

    assert allreduce_norm.residual_norm is _residual_norm
    monkeypatch.setattr(allreduce_norm, "tensor_model_parallel_all_reduce", lambda x: x)
    branch = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    residual = torch.ones(2, 4, dtype=torch.float32)
    weight = torch.ones(4)
    args = (branch, residual, weight, weight, weight, weight, 1e-5)
    kwargs = dict(shared=torch.ones_like(branch), shared_scale=weight)
    expected = _residual_norm(*args, **kwargs)
    residual_out, next_input, quantized = allreduce_norm.allreduce_residual_norm(*args, workspace=None, **kwargs)
    torch.testing.assert_close((residual_out, next_input), expected)
    assert quantized is None
