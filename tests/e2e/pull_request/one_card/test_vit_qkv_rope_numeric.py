#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Hardware CI: numeric equivalence of the fused ``vit_qkv_rope`` op.

Runs on the A2 hardware gate (vs the CPU-only ``tests/ut`` suite, where the
NPU-guarded numeric comparisons are skipped). Mirrors
``tests/ut/ops/test_vit_qkv_rope.py``: the fused output must match the
decomposed split + NeoX-half RoPE reference within the documented Q/K
tolerances (fp16 1e-2, bf16 2e-2), with the V pass-through bit-exact.
"""

import pytest
import torch

from vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope import vit_qkv_rope
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

NUM_HEADS = 16
HEAD_DIM = 80  # MinerU2.5-Pro vision encoder: embed_dim 1280 / 16 heads


def reference(qkv, cos, sin, num_heads, head_dim):
    """Decomposed split + NeoX-half RoPE reference (fp32 compute)."""
    seq, batch, _ = qkv.shape
    q_size = num_heads * head_dim
    kv_size = num_heads * head_dim
    half = head_dim // 2

    q = qkv[..., :q_size].view(seq, batch, num_heads, head_dim).float()
    k = qkv[..., q_size : q_size + kv_size].view(seq, batch, num_heads, head_dim).float()
    v = qkv[..., q_size + kv_size :].view(seq, batch, num_heads, head_dim)

    cos_full = torch.cat([cos.float(), cos.float()], dim=-1).view(seq, 1, 1, head_dim)
    sin_full = torch.cat([sin.float(), sin.float()], dim=-1).view(seq, 1, 1, head_dim)

    def neox_half_rope(x):
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([-x2, x1], dim=-1) * sin_full + x * cos_full

    q_out = neox_half_rope(q).to(qkv.dtype).transpose(0, 1)
    k_out = neox_half_rope(k).to(qkv.dtype).transpose(0, 1)
    v_out = v.transpose(0, 1)
    return q_out, k_out, v_out


def _make_inputs(seq, batch, dtype, seed=42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    width = 3 * NUM_HEADS * HEAD_DIM
    qkv = (torch.randn(seq, batch, width, generator=gen) * 0.5).to(dtype).to("npu")
    cos = (torch.rand(seq, HEAD_DIM // 2, generator=gen) * 2 - 1).to(dtype).to("npu")
    sin = (torch.rand(seq, HEAD_DIM // 2, generator=gen) * 2 - 1).to(dtype).to("npu")
    return qkv, cos, sin


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("seq,batch", [(32, 1), (5476, 1)])
def test_vit_qkv_rope_matches_reference(dtype, tol, seq, batch):
    init_device_properties_triton()
    qkv, cos, sin = _make_inputs(seq, batch, dtype)

    q, k, v = vit_qkv_rope(qkv, cos.contiguous(), sin.contiguous(), NUM_HEADS, NUM_HEADS, HEAD_DIM)
    rq, rk, rv = reference(qkv, cos, sin, NUM_HEADS, HEAD_DIM)

    assert q.shape == rq.shape
    assert k.shape == rk.shape
    assert v.shape == rv.shape
    assert (q.float() - rq.float()).abs().max().item() <= tol
    assert (k.float() - rk.float()).abs().max().item() <= tol
    assert (v.float() - rv.float()).abs().max().item() == 0.0


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("seq", [39, 40, 41, 79, 81])
def test_vit_qkv_rope_core_boundary_tokens(dtype, tol, seq):
    """Token counts around the vector-core count exercise the front/tail
    core partitioning (uneven splits must match the reference too)."""
    init_device_properties_triton()
    qkv, cos, sin = _make_inputs(seq, 1, dtype, seed=seq)

    q, k, v = vit_qkv_rope(qkv, cos.contiguous(), sin.contiguous(), NUM_HEADS, NUM_HEADS, HEAD_DIM)
    rq, rk, rv = reference(qkv, cos, sin, NUM_HEADS, HEAD_DIM)

    assert (q.float() - rq.float()).abs().max().item() <= tol
    assert (k.float() - rk.float()).abs().max().item() <= tol
    assert (v.float() - rv.float()).abs().max().item() == 0.0
