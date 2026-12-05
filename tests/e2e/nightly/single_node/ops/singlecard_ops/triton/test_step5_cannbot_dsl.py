# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from test_step5_fused_qknorm_rope import assert_bf16_close, build_rope_cache, fused_qknorm_rope, torch_ref

from vllm_ascend.ops.cannbot_dsl.step5 import is_step5_dsl_available


@pytest.mark.skipif(not is_step5_dsl_available(), reason="Requires the CANNBot-DSL runtime on Ascend 950")
@pytest.mark.parametrize(
    "rotary_pairs,weight_dtype",
    ((64, torch.bfloat16), (96, torch.bfloat16), (32, torch.float32), (96, torch.float32)),
)
@pytest.mark.parametrize("num_q_heads", (4, 16))
@pytest.mark.parametrize("tokens", (1, 257))
def test_step5_qknorm_rope_packed_projection(rotary_pairs, weight_dtype, num_q_heads, tokens):
    head_dim = 192
    width = (num_q_heads + 2) * head_dim
    padding = 1552 if rotary_pairs == 32 else 1536
    qkv = torch.randn(tokens, width + padding, device="npu", dtype=torch.bfloat16)[:, :width]
    assert qkv.stride(0) == width + padding
    qw, kw = (
        torch.nn.Parameter(weight, requires_grad=False)
        for weight in torch.randn(2, head_dim, device="npu", dtype=weight_dtype)
    )
    cos, sin = build_rope_cache(1024, rotary_pairs, 1e7, "npu")
    cos, sin = torch.cat((cos, sin), dim=1).chunk(2, dim=1)
    assert not cos.is_contiguous()
    positions = torch.randint(0, 1024, (tokens,), device="npu", dtype=torch.int64)
    geometry = dict(
        num_q_heads=num_q_heads,
        num_kv_heads=1,
        rotary_pairs=rotary_pairs,
        eps=1e-5,
        norm_weight_bias=1.0,
    )
    actual = fused_qknorm_rope(qkv, qw, kw, cos, sin, positions, head_dim=head_dim, **geometry)
    expected = torch_ref(qkv, qw, kw, cos, sin, positions, **geometry)
    assert_bf16_close(actual[0], expected[0], "q")
    assert_bf16_close(actual[1], expected[1], "k")
    assert torch.equal(actual[2].view(torch.int16), expected[2].view(torch.int16))


@pytest.mark.skipif(not is_step5_dsl_available(), reason="Requires the CANNBot-DSL runtime on Ascend 950")
def test_step5_qknorm_rope_uses_only_requested_cache_columns():
    head_dim, num_heads, tokens = 192, 16, 257
    qkv = torch.randn(tokens, (num_heads + 2) * head_dim, device="npu", dtype=torch.bfloat16)
    qw, kw = torch.randn(2, head_dim, device="npu", dtype=qkv.dtype)
    cos, sin = build_rope_cache(1024, 96, 1e7, "npu")
    positions = torch.arange(tokens, device="npu", dtype=torch.int64)
    geometry = dict(num_q_heads=num_heads, num_kv_heads=1, rotary_pairs=64, eps=1e-5, norm_weight_bias=1.0)
    actual = fused_qknorm_rope(qkv, qw, kw, cos, sin, positions, head_dim=head_dim, **geometry)
    expected = torch_ref(qkv, qw, kw, cos[:, :64], sin[:, :64], positions, **geometry)
    assert_bf16_close(actual[0], expected[0], "q")
    assert_bf16_close(actual[1], expected[1], "k")
    assert torch.equal(actual[2].view(torch.int16), expected[2].view(torch.int16))
