#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import pytest
import torch

from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

NUM_HEADS = 16
HEAD_DIM = 80


def reference(qkv, cos, sin, num_heads, head_dim):
    seq, batch, _ = qkv.shape
    half = head_dim // 2
    q, k, v = qkv.view(seq, batch, 3, num_heads, head_dim).unbind(2)

    cos_full = torch.cat([cos.float(), cos.float()], dim=-1).view(seq, 1, 1, head_dim)
    sin_full = torch.cat([sin.float(), sin.float()], dim=-1).view(seq, 1, 1, head_dim)

    def neox_half_rope(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([-x2, x1], dim=-1) * sin_full + x * cos_full

    q_out = neox_half_rope(q.float()).to(qkv.dtype).transpose(0, 1)
    k_out = neox_half_rope(k.float()).to(qkv.dtype).transpose(0, 1)
    v_out = v.transpose(0, 1)
    return q_out, k_out, v_out


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize(
    "seq,batch,head_dim",
    [(seq, 1, HEAD_DIM) for seq in (0, 1, 32, 39, 40, 41, 79, 80, 81, 5476)]
    + [(100, 3, HEAD_DIM), (128, 1, 56), (128, 1, 64), (128, 1, 72)],
)
def test_vit_qkv_rope_matches_reference(dtype, tol, seq, batch, head_dim):
    init_device_properties_triton()
    gen = torch.Generator(device="cpu").manual_seed(seq)
    width = 3 * NUM_HEADS * head_dim
    qkv = (torch.randn(seq, batch, width, generator=gen) * 0.5).to(dtype)
    angles = torch.randn(seq, head_dim // 2, generator=gen)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    rq, rk, rv = reference(qkv, cos, sin, NUM_HEADS, head_dim)
    q, k, v = torch.ops.vllm.vit_qkv_rope(qkv.npu(), cos.npu(), sin.npu(), NUM_HEADS, NUM_HEADS, head_dim)
    threshold = 2**-9 if dtype == torch.float16 else 2**-6
    for actual, expected in ((q, rq), (k, rk)):
        assert actual.shape == expected.shape
        assert actual.dtype == expected.dtype
        if actual.numel() == 0:
            continue
        error = (actual.cpu().float() - expected.float()).abs()
        assert error.max().item() <= tol
        close = error <= threshold * (1 + expected.float().abs())
        assert close.float().mean().item() >= 0.99
    assert v.dtype == rv.dtype
    assert torch.equal(v.cpu().view(torch.int16), rv.view(torch.int16))
