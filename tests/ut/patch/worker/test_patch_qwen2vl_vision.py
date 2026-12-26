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

import subprocess
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.models.qwen2_vl import Qwen2VisionAttention

import vllm_ascend.patch.worker.patch_qwen2vl_vision as patch_qwen2vl_vision

SEQ, BATCH, HEADS, HEAD_DIM = 12, 1, 16, 80


class _StubAttention:
    def __init__(self, tp_size=1, head_dim=HEAD_DIM):
        self.tp_size = tp_size
        self.hidden_size_per_attention_head = head_dim
        self.num_attention_heads_per_partition = HEADS
        self.qkv = Mock(return_value=(torch.zeros(SEQ, BATCH, 3 * HEADS * HEAD_DIM), None))


def _resolve_fused_op(monkeypatch, op):
    monkeypatch.setattr(Qwen2VisionAttention, "_fused_op", op, raising=False)


def test_op_registered_via_ops_package_without_kernel_import():
    code = textwrap.dedent("""
        import torch
        import vllm_ascend.patch.worker
        import vllm_ascend.ops

        assert getattr(torch.ops.vllm, "vit_qkv_rope", None) is not None
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"stderr:\n{r.stderr[-2000:]}"


def test_forward_is_replaced():
    assert Qwen2VisionAttention.forward is patch_qwen2vl_vision._fused_qwen2_vision_attention_forward


def test_original_forward_kept_for_fallback():
    original = patch_qwen2vl_vision._ORIGINAL_FORWARD
    assert original is not None
    assert original is not patch_qwen2vl_vision._fused_qwen2_vision_attention_forward


@pytest.mark.parametrize("supported,registered", [(True, True), (True, False), (False, True)])
def test_device_gate_and_registration(monkeypatch, supported, registered):
    profile = Mock()
    profile.supports.return_value = supported
    monkeypatch.setattr(patch_qwen2vl_vision, "get_current_hardware_profile", lambda: profile)
    monkeypatch.delattr(Qwen2VisionAttention, "_fused_op", raising=False)
    op = Mock()
    namespace = SimpleNamespace(vit_qkv_rope=op) if registered else SimpleNamespace()
    monkeypatch.setattr(patch_qwen2vl_vision, "torch", SimpleNamespace(ops=SimpleNamespace(vllm=namespace)))
    expected = op if supported and registered else None
    assert patch_qwen2vl_vision._get_fused_op() is expected
    assert patch_qwen2vl_vision._get_fused_op() is expected
    profile.supports.assert_called_once_with(patch_qwen2vl_vision.HardwareCapability.VIT_QKV_ROPE_FUSION)
    if not supported:
        original = Mock()
        monkeypatch.setattr(patch_qwen2vl_vision, "_ORIGINAL_FORWARD", original)
        attention = _StubAttention()
        patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(attention, "x", "cu", torch.ones(1), torch.ones(1))
        attention.qkv.assert_not_called()
        op.assert_not_called()
        original.assert_called_once()


def test_falls_back_when_fused_op_is_none(monkeypatch):
    sentinel = object()
    original = Mock(return_value=sentinel)
    monkeypatch.setattr(patch_qwen2vl_vision, "_ORIGINAL_FORWARD", original)
    _resolve_fused_op(monkeypatch, None)

    self = _StubAttention()
    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(self, "x", "cu", "cos", "sin", 7)
    assert out is sentinel
    original.assert_called_once_with(self, "x", "cu", "cos", "sin", 7)


@pytest.mark.parametrize("tp_size,head_dim", [(2, HEAD_DIM), (1, HEAD_DIM + 1)])
def test_falls_back_on_guard_conditions(monkeypatch, tp_size, head_dim):
    sentinel = object()
    original = Mock(return_value=sentinel)
    monkeypatch.setattr(patch_qwen2vl_vision, "_ORIGINAL_FORWARD", original)
    fused_op = Mock()
    _resolve_fused_op(monkeypatch, fused_op)

    self = _StubAttention(tp_size=tp_size, head_dim=head_dim)
    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(self, "x", "cu", "cos", "sin", None)
    assert out is sentinel
    fused_op.assert_not_called()
    original.assert_called_once()


def test_kernel_exception_disables_fused_op_once(monkeypatch):
    sentinel = object()
    original = Mock(return_value=sentinel)
    monkeypatch.setattr(patch_qwen2vl_vision, "_ORIGINAL_FORWARD", original)

    raising_op = Mock(side_effect=RuntimeError("boom"))

    _resolve_fused_op(monkeypatch, raising_op)

    self = _StubAttention()
    x = torch.randn(SEQ, BATCH, 4)
    cos = torch.randn(SEQ, HEAD_DIM // 2)
    sin = torch.randn(SEQ, HEAD_DIM // 2)
    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(self, x, "cu", cos, sin, None)
    assert out is sentinel
    original.assert_called_once()
    raising_op.assert_called_once()
    assert Qwen2VisionAttention._fused_op is None

    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(self, x, "cu", cos, sin, None)
    assert out is sentinel
    assert original.call_count == 2
    raising_op.assert_called_once()


@pytest.mark.parametrize("batch", [1, 3])
def test_fused_path_wires_qkv_outputs_into_attention(monkeypatch, batch):
    q = torch.randn(batch, SEQ, HEADS, HEAD_DIM)
    k = torch.randn(batch, SEQ, HEADS, HEAD_DIM)
    v = torch.randn(batch, SEQ, HEADS, HEAD_DIM)
    cos = torch.randn(SEQ, HEAD_DIM // 2)
    sin = torch.randn(SEQ, HEAD_DIM // 2)

    def fake_op(**kwargs):
        assert kwargs["qkv"].shape == (SEQ, batch, 3 * HEADS * HEAD_DIM)
        assert kwargs["num_q_heads"] == HEADS
        assert kwargs["num_kv_heads"] == HEADS
        assert kwargs["head_size"] == HEAD_DIM
        assert kwargs["cos"].shape == cos.shape
        assert kwargs["sin"].shape == sin.shape
        return q, k, v

    context = torch.randn(batch, SEQ, HEADS, HEAD_DIM)
    attn = Mock(return_value=context)
    proj_out = torch.randn(SEQ, batch, 4)
    proj = Mock(return_value=(proj_out, None))

    self = SimpleNamespace(
        qkv=Mock(return_value=(torch.randn(SEQ, batch, 3 * HEADS * HEAD_DIM), None)),
        attn=attn,
        proj=proj,
        tp_size=1,
        hidden_size_per_attention_head=HEAD_DIM,
        num_attention_heads_per_partition=HEADS,
    )
    _resolve_fused_op(monkeypatch, fake_op)

    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(
        self, torch.randn(SEQ, batch, 4), "cu", cos, sin, None
    )

    attn_args = attn.call_args
    assert attn_args.kwargs["query"] is q
    assert attn_args.kwargs["key"] is k
    assert attn_args.kwargs["value"] is v
    expected = torch.stack([row.reshape(SEQ, HEADS * HEAD_DIM) for row in context], dim=1)
    torch.testing.assert_close(proj.call_args.args[0], expected, rtol=0, atol=0)
    assert out is proj_out
