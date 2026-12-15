# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch
import torch_npu
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb

from vllm_ascend.models.deepseek_v41.vision import DeepseekV41VisionAttention


def _rotate(x, cos, sin):
    cos = torch.cat((cos, cos), dim=-1)[None, :, None, :]
    sin = torch.cat((sin, sin), dim=-1)[None, :, None, :]
    if x.device.type == "npu":
        return torch_npu.npu_rotary_mul(x.float(), cos, sin, rotary_mode="half").to(x.dtype)
    left, right = x.float().chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    return (x.float() * cos + rotated * sin).to(x.dtype)


def _attention_fixture():
    attention = DeepseekV41VisionAttention.__new__(DeepseekV41VisionAttention)
    nn.Module.__init__(attention)
    attention.hidden_size = 1024
    attention.n_heads = 16
    attention.head_dim = 64
    attention.apply_rotary_emb = _rotate
    return attention


def _reference(qkv, cos, sin):
    q, k, v = (x.view(-1, 16, 64) for x in qkv.chunk(3, dim=-1))
    q, k = _rotate(torch.stack((q, k)), cos, sin).unbind()
    return q, k, v


def _inputs(tokens, dtype, device):
    gen = torch.Generator().manual_seed(796)
    qkv = torch.randn(tokens, 3072, generator=gen).to(dtype=dtype, device=device)
    angles = torch.randn(tokens, 32, generator=gen)
    return qkv, angles.cos().to(device), angles.sin().to(device)


@pytest.mark.parametrize("tokens,dtype", [(1, torch.bfloat16), (127, torch.float16), (1024, torch.bfloat16)])
def test_dsv41_vision_rotary_preserves_qk_and_fia_layout(tokens, dtype):
    attention = _attention_fixture()
    args = _inputs(tokens, dtype, "npu")
    old_q, old_k, old_v = _reference(*args)
    q, k, v = attention._rotate_projected_qkv(*args)
    for expected, actual in zip((old_q, old_k, old_v), (q, k, v)):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    assert q.is_contiguous() and k.is_contiguous()
    assert v.stride() == old_v.stride()

    def fia(q, k, v):
        lengths = [tokens // 2, tokens] if tokens > 1 else [tokens]
        return torch_npu.npu_fused_infer_attention_score(
            q,
            k,
            v.contiguous(),
            actual_seq_lengths=lengths,
            actual_seq_lengths_kv=lengths,
            num_heads=16,
            num_key_value_heads=16,
            input_layout="TND",
            scale=0.125,
        )[0]

    def run_attention(q, k, v, *, cu_seqlens, max_seqlen):
        assert cu_seqlens is boundaries
        assert max_seqlen is max_length
        return fia(q.squeeze(0), k.squeeze(0), v.squeeze(0)).unsqueeze(0)

    boundaries = torch.tensor([0, tokens], dtype=torch.int32)
    max_length = torch.tensor(tokens, dtype=torch.int32)
    attention.wqkv = nn.Identity()
    attention.attn = run_attention
    attention.wo = nn.Identity()
    qkv, cos, sin = args
    actual = attention(qkv, cos.unsqueeze(1), sin.unsqueeze(1), boundaries, max_length)
    torch.testing.assert_close(actual, fia(old_q, old_k, old_v).view(tokens, 1024), rtol=0, atol=0)


def test_dsv41_vision_rotary_refreshes_projected_rows_and_angles_on_replay():
    attention = _attention_fixture()
    qkv, cos, sin = _inputs(127, torch.bfloat16, "npu")
    attention._rotate_projected_qkv(qkv, cos, sin)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured = attention._rotate_projected_qkv(qkv, cos, sin)
    qkv.mul_(-1)
    cos.neg_()
    sin.copy_(sin.roll(1, dims=0))
    graph.replay()
    torch.npu.synchronize()
    for expected, actual in zip(_reference(qkv, cos, sin), captured):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


@pytest.mark.parametrize(
    "device,dtype,contiguous,optimized",
    [
        ("cpu", torch.float32, True, False),
        ("cpu", torch.bfloat16, True, False),
        ("npu", torch.float32, True, False),
        ("npu", torch.bfloat16, False, False),
        ("npu", torch.bfloat16, True, True),
        ("npu", torch.float16, True, True),
    ],
)
def test_dsv41_vision_rotary_dispatch_and_fallback(device, dtype, contiguous, optimized):
    attention = _attention_fixture()
    with set_current_vllm_config(VllmConfig()):
        rotary = ApplyRotaryEmb(enforce_enable=True, is_neox_style=True, enable_fp32_compute=True)
    if device == "cpu":
        attention.apply_rotary_emb = lambda x, cos, sin: ApplyRotaryEmb.forward_static(
            x, cos, sin, is_neox_style=True, enable_fp32_compute=True
        )
    else:
        attention.apply_rotary_emb = rotary
    qkv, cos, sin = _inputs(17 if contiguous else 34, dtype, device)
    if not contiguous:
        qkv, cos, sin = qkv[::2], cos[::2], sin[::2]
    assert qkv.is_contiguous() == contiguous
    q, k, v = (x.view(17, 16, 64) for x in qkv.chunk(3, dim=-1))
    expected_q, expected_k = attention.apply_rotary_emb(torch.stack((q, k)), cos, sin).unbind()
    rotate = Mock(wraps=attention._rotate_projected_qkv)
    attention._rotate_projected_qkv = rotate
    attention.wqkv = nn.Identity()
    attention.wo = nn.Identity()
    received: list[torch.Tensor] = []

    def attend(q, k, v, **kwargs):
        received.extend((q.squeeze(0), k.squeeze(0), v.squeeze(0)))
        return q

    attention.attn = attend
    result = attention(qkv, cos.unsqueeze(1), sin.unsqueeze(1))
    assert rotate.call_count == int(optimized)
    for expected, actual in zip((expected_q, expected_k, v), received):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(result, expected_q.reshape(17, 1024), rtol=0, atol=0)
