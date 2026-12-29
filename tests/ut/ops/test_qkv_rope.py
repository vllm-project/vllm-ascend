# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch

from vllm_ascend.ops.fused_llama_decode import can_use_qkv_rope


def _make_inputs(hidden=1536, q_heads=16, kv_heads=2, t=1):
    x = torch.empty(t, hidden, dtype=torch.bfloat16)
    weight = torch.empty((q_heads + 2 * kv_heads) * 128, hidden, dtype=torch.bfloat16)
    cos = torch.empty(1, 1, 128, dtype=torch.bfloat16)
    sin = torch.empty(1, 1, 128, dtype=torch.bfloat16)
    return x, weight, cos, sin


def test_can_use_qkv_rope_accepts_supported_shapes():
    x, weight, cos, sin = _make_inputs()
    assert can_use_qkv_rope(x, weight, cos, sin, 16, 2)

    x2, weight2, cos2, sin2 = _make_inputs(hidden=2048)
    assert can_use_qkv_rope(x2, weight2, cos2, sin2, 16, 2)


def test_can_use_qkv_rope_rejects_unsupported_inputs():
    x, weight, cos, sin = _make_inputs()
    assert not can_use_qkv_rope(x.float(), weight, cos, sin, 16, 2)
    assert not can_use_qkv_rope(x, weight.float(), cos, sin, 16, 2)
    assert not can_use_qkv_rope(x, weight, cos.float(), sin, 16, 2)

    x_t2, _, _, _ = _make_inputs(t=2)
    assert not can_use_qkv_rope(x_t2, weight, cos, sin, 16, 2)

    x_bad_hidden, _, _, _ = _make_inputs(hidden=1537)
    assert not can_use_qkv_rope(x_bad_hidden, weight, cos, sin, 16, 2)

    x_big, weight_big, _, _ = _make_inputs(hidden=4128)
    assert not can_use_qkv_rope(x_big, weight_big, cos, sin, 16, 2)

    assert not can_use_qkv_rope(x, weight[: weight.shape[0] - 128].contiguous(), cos, sin, 16, 2)
    assert not can_use_qkv_rope(x, weight, cos[..., :64].contiguous(), sin, 16, 2)
    assert not can_use_qkv_rope(x, weight, cos, sin, 0, 2)
    assert not can_use_qkv_rope(x, weight, cos, sin, 16, 0)
    assert not can_use_qkv_rope(x, weight, cos, sin.to("meta"), 16, 2)
