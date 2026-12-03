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
"""Tests for the fused ``vit_qkv_rope`` op (Qwen2-VL vision QKV split + RoPE)."""

import subprocess

import pytest
import torch

import vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope as vit_split_qkv_rope
from vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope import vit_qkv_rope

NUM_HEADS = 16
HEAD_DIM = 80  # MinerU2.5-Pro vision encoder: embed_dim 1280 / 16 heads


def _has_npu() -> bool:
    """Mirror tests/ut/conftest.py NPU detection (npu-smi based)."""
    try:
        subprocess.run(["npu-smi", "info"], capture_output=True, check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


NPU_AVAILABLE = _has_npu()


def _reference(qkv, cos, sin, num_heads, head_dim):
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


def _make_inputs(seq, batch, dtype, device, seed=42):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    width = 3 * NUM_HEADS * HEAD_DIM
    qkv = (torch.randn(seq, batch, width, generator=gen) * 0.5).to(dtype).to(device)
    cos = (torch.rand(seq, HEAD_DIM // 2, generator=gen) * 2 - 1).to(dtype).to(device)
    sin = (torch.rand(seq, HEAD_DIM // 2, generator=gen) * 2 - 1).to(dtype).to(device)
    return qkv, cos, sin


@pytest.mark.skipif(not NPU_AVAILABLE, reason="numeric kernel test requires a real NPU")
@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("seq,batch", [(32, 1), (5476, 1)])
def test_vit_qkv_rope_matches_reference(dtype, tol, seq, batch):
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()
    qkv, cos, sin = _make_inputs(seq, batch, dtype, "npu")

    q, k, v, gate = torch.ops.vllm.vit_qkv_rope(
        qkv=qkv,
        cos=cos.contiguous(),
        sin=sin.contiguous(),
        num_q_heads=NUM_HEADS,
        num_kv_heads=NUM_HEADS,
        head_size=HEAD_DIM,
    )
    rq, rk, rv = _reference(qkv, cos, sin, NUM_HEADS, HEAD_DIM)

    assert q.shape == rq.shape
    assert k.shape == rk.shape
    assert v.shape == rv.shape
    assert gate.shape == (batch, seq, 0)
    assert (q.float() - rq.float()).abs().max().item() <= tol
    assert (k.float() - rk.float()).abs().max().item() <= tol
    assert (v.float() - rv.float()).abs().max().item() == 0.0


def test_op_registered_as_torch_ops_vllm():
    # Importing the kernel module runs direct_register_custom_op at import time.
    assert hasattr(torch.ops.vllm, "vit_qkv_rope")


def test_fake_impl_output_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    seq, batch = 64, 2
    with FakeTensorMode():
        qkv, cos, sin = _make_inputs(seq, batch, torch.bfloat16, "cpu")
        q, k, v, gate = torch.ops.vllm.vit_qkv_rope(
            qkv=qkv,
            cos=cos,
            sin=sin,
            num_q_heads=NUM_HEADS,
            num_kv_heads=NUM_HEADS,
            head_size=HEAD_DIM,
        )
    assert q.shape == (batch, seq, NUM_HEADS, HEAD_DIM)
    assert k.shape == (batch, seq, NUM_HEADS, HEAD_DIM)
    assert v.shape == (batch, seq, NUM_HEADS, HEAD_DIM)
    assert gate.shape == (batch, seq, 0)


class _RecordingKernel:
    """Stands in for the @triton.jit kernel and records the launch."""

    def __init__(self, captured):
        self._captured = captured

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self._captured["grid"] = grid
            self._captured["args"] = args

        return launch


@pytest.mark.parametrize(
    "seq,batch,exp_grid,exp_front,exp_front_each,exp_tail_each",
    [
        (32, 1, 32, 32, 1, 0),
        (100, 3, 40, 20, 8, 7),
    ],
)
def test_kernel_launch_grid_and_token_partitioning(
    monkeypatch, seq, batch, exp_grid, exp_front, exp_front_each, exp_tail_each
):
    captured: dict = {}
    monkeypatch.setattr(vit_split_qkv_rope, "vit_qkv_rope_kernel", _RecordingKernel(captured))

    qkv, cos, sin = _make_inputs(seq, batch, torch.bfloat16, "cpu")
    vit_qkv_rope(qkv, cos, sin, NUM_HEADS, NUM_HEADS, HEAD_DIM)

    assert captured["grid"] == (exp_grid,)
    args = captured["args"]
    # Kernel signature: 11 tensor pointers, then the scalars under test.
    num_tokens, front_core_num, front_each, tail_each, sequence, batch_arg = args[11:17]
    assert num_tokens == seq * batch
    assert front_core_num == exp_front
    assert front_each == exp_front_each
    assert tail_each == exp_tail_each
    assert sequence == seq
    assert batch_arg == batch
    # RMSNorm/bias pointers are compiled out but must still be passed.
    assert all(arg.shape == (1,) for arg in args[1:5])
