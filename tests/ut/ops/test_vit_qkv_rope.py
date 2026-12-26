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

import vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope as op
from vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope import vit_qkv_rope

NUM_HEADS = 16
HEAD_DIM = 80


def _make_inputs(seq, batch, dtype):
    qkv = torch.empty(seq, batch, 3 * NUM_HEADS * HEAD_DIM, dtype=dtype)
    cos = torch.empty(seq, HEAD_DIM // 2, dtype=dtype)
    return qkv, cos, torch.empty_like(cos)


@pytest.mark.parametrize(
    "case",
    ["width", "cos_shape", "sin_shape", "dtype", "qkv_stride", "cos_stride", "sin_stride", "cos_device", "sin_device"],
)
def test_vit_qkv_rope_rejects_unsupported_inputs(case):
    qkv, cos, sin = _make_inputs(8, 2, torch.float16)
    if case == "width":
        qkv = qkv[..., :-1].contiguous()
    elif case == "cos_shape":
        cos = cos[:, :-4].contiguous()
    elif case == "sin_shape":
        sin = sin[:, :-4].contiguous()
    elif case == "dtype":
        qkv, cos, sin = qkv.float(), cos.float(), sin.float()
    elif case == "qkv_stride":
        qkv = qkv.transpose(0, 1).contiguous().transpose(0, 1)
    elif case == "cos_stride":
        cos = cos.T.contiguous().T
    elif case == "sin_stride":
        sin = sin.T.contiguous().T
    elif case == "cos_device":
        cos = cos.to("meta")
    elif case == "sin_device":
        sin = sin.to("meta")
    with pytest.raises(ValueError):
        vit_qkv_rope(qkv, cos, sin, NUM_HEADS, NUM_HEADS, HEAD_DIM)


@pytest.mark.parametrize("case", ["odd_head_size", "gqa", "negative_heads", "cos_dtype"])
def test_vit_qkv_rope_rejects_invalid_geometry(case):
    qkv, cos, sin = _make_inputs(32, 1, torch.bfloat16)
    if case == "odd_head_size":
        args = (NUM_HEADS, NUM_HEADS, HEAD_DIM + 1)
    elif case == "gqa":
        qkv = torch.randn(32, 1, NUM_HEADS * HEAD_DIM + 2 * 8 * HEAD_DIM, dtype=torch.bfloat16)
        args = (NUM_HEADS, 8, HEAD_DIM)
    elif case == "negative_heads":
        args = (-NUM_HEADS, NUM_HEADS, HEAD_DIM)
    elif case == "cos_dtype":
        cos = cos.to(torch.float32)
        args = (NUM_HEADS, NUM_HEADS, HEAD_DIM)
    with pytest.raises(ValueError):
        vit_qkv_rope(qkv, cos.contiguous(), sin.contiguous(), *args)


@pytest.mark.parametrize("seq,batch", [(0, 1), (8, 0)])
def test_empty_input_skips_launch(monkeypatch, seq, batch):
    monkeypatch.setattr(op, "vit_qkv_rope_kernel", None)
    inputs = _make_inputs(seq, batch, torch.bfloat16)
    for t in vit_qkv_rope(*inputs, NUM_HEADS, NUM_HEADS, HEAD_DIM):
        assert t.shape == (batch, seq, NUM_HEADS, HEAD_DIM)
        assert t.device == inputs[0].device
        assert t.dtype == inputs[0].dtype


def test_fake_impl_output_shapes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    seq, batch = 64, 2
    with FakeTensorMode():
        qkv, cos, sin = _make_inputs(seq, batch, torch.bfloat16)
        q, k, v = torch.ops.vllm.vit_qkv_rope(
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


@pytest.mark.parametrize(
    "seq,batch,grid,partition",
    [(32, 1, 32, (32, 1, 0)), (80, 1, 40, (40, 2, 2)), (100, 3, 40, (20, 8, 7))],
)
def test_kernel_launch_grid_and_token_partitioning(monkeypatch, seq, batch, grid, partition):
    from unittest.mock import Mock

    launch = Mock()
    monkeypatch.setattr(op, "_core_num", lambda: 40)
    monkeypatch.setattr(op, "vit_qkv_rope_kernel", {(grid,): launch})
    vit_qkv_rope(*_make_inputs(seq, batch, torch.bfloat16), NUM_HEADS, NUM_HEADS, HEAD_DIM)
    launch.assert_called_once()
    assert launch.call_args.args[6:] == (*partition, seq, batch, NUM_HEADS, HEAD_DIM)
