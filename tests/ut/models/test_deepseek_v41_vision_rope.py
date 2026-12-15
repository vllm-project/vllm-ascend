# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from torch import nn

from vllm_ascend.models.deepseek_v41.vision import DeepseekV41VisionAttention


def _attention():
    attention = DeepseekV41VisionAttention.__new__(DeepseekV41VisionAttention)
    nn.Module.__init__(attention)
    attention.hidden_size = 32
    attention.n_heads = 2
    attention.head_dim = 16
    return attention


def _rotary(x, cos, sin):
    dtype = x.dtype
    left, right = x.float().chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).to(
        dtype
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 17, 129])
def test_projected_qkv_rotation_matches_stacked_reference(dtype, tokens):
    gen = torch.Generator().manual_seed(42)
    qkv = torch.randn(tokens, 96, generator=gen).to(dtype)
    angles = torch.randn(tokens, 8, generator=gen)
    cos, sin = angles.cos(), angles.sin()
    q, k, v = (x.view(tokens, 2, 16) for x in qkv.chunk(3, dim=-1))
    expected_q, expected_k = _rotary(torch.stack((q, k)), cos, sin).unbind()
    attention = _attention()

    def rotary(x, cos, sin):
        assert x.dtype == torch.float32
        assert x.is_contiguous()
        return _rotary(x, cos, sin)

    attention.apply_rotary_emb = rotary
    actual_q, actual_k, actual_v = attention._rotate_projected_qkv(qkv, cos, sin)
    for actual, expected in zip(
        (actual_q, actual_k, actual_v), (expected_q, expected_k, v)
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual_q.is_contiguous() and actual_k.is_contiguous()
    assert actual_v.stride() == v.stride()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_cpu_forward_uses_stacked_fallback(dtype, monkeypatch):
    attention = _attention()
    attention.wqkv = nn.Identity()
    attention.wo = nn.Identity()
    attention.apply_rotary_emb = _rotary
    attention.attn = lambda q, k, v, **kwargs: q

    def unexpected_fast_path(*args):
        pytest.fail("CPU input must use the fallback")

    monkeypatch.setattr(attention, "_rotate_projected_qkv", unexpected_fast_path)
    qkv = torch.randn(34, 96).to(dtype)[::2]
    cos, sin = torch.randn(17, 8), torch.randn(17, 8)
    q, k, _ = (x.view(17, 2, 16) for x in qkv.chunk(3, dim=-1))
    expected_q, _ = _rotary(torch.stack((q, k)), cos, sin).unbind()
    actual = attention(qkv, cos.unsqueeze(1), sin.unsqueeze(1))
    torch.testing.assert_close(actual, expected_q.reshape(17, 32), rtol=0, atol=0)
