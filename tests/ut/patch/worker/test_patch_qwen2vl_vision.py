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
"""Patch tests for the fused Qwen2-VL vision QKV+RoPE forward."""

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
    """Minimal stand-in for Qwen2VisionAttention attribute access."""

    def __init__(self, tp_size=1, head_dim=HEAD_DIM):
        self.tp_size = tp_size
        self.hidden_size_per_attention_head = head_dim
        self.num_attention_heads_per_partition = HEADS
        self.qkv = Mock(return_value=(torch.zeros(SEQ, BATCH, 3 * HEADS * HEAD_DIM), None))


def _resolve_fused_op(monkeypatch, op):
    """Pretend the op was already resolved to ``op`` on the patched class."""
    monkeypatch.setattr(Qwen2VisionAttention, "_fused_op", op, raising=False)


def test_op_registered_via_ops_package_without_kernel_import():
    """A normal worker loads the patch module and pulls in `vllm_ascend.ops`
    transitively; the op lookup must succeed through the HAS_TRITON
    registration list in `vllm_ascend/ops/__init__.py`, without this test (or
    the worker) importing the kernel module directly (Tflowers-0129, PR
    24518)."""
    code = textwrap.dedent("""
        import torch
        import vllm_ascend.patch.worker.patch_qwen2vl_vision  # normal worker load
        import vllm_ascend.ops  # pulled in transitively by the worker chain

        assert getattr(torch.ops.vllm, "vit_qkv_rope", None) is not None
        print("OK")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"stderr:\n{r.stderr[-2000:]}"
    assert "OK" in r.stdout


def test_forward_is_replaced():
    assert Qwen2VisionAttention.forward is patch_qwen2vl_vision._fused_qwen2_vision_attention_forward


def test_original_forward_kept_for_fallback():
    original = patch_qwen2vl_vision._ORIGINAL_FORWARD
    assert original is not None
    assert original is not patch_qwen2vl_vision._fused_qwen2_vision_attention_forward


def test_get_fused_op_returns_registered_op(monkeypatch):
    pytest.importorskip("vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope")
    monkeypatch.delattr(Qwen2VisionAttention, "_fused_op", raising=False)
    op = patch_qwen2vl_vision._get_fused_op()
    assert op is torch.ops.vllm.vit_qkv_rope
    assert Qwen2VisionAttention._fused_op is op


def test_get_fused_op_returns_none_when_not_registered(monkeypatch):
    stub_torch = SimpleNamespace(ops=SimpleNamespace(vllm=SimpleNamespace()))
    monkeypatch.setattr(patch_qwen2vl_vision, "torch", stub_torch)
    monkeypatch.delattr(Qwen2VisionAttention, "_fused_op", raising=False)
    assert patch_qwen2vl_vision._get_fused_op() is None
    assert Qwen2VisionAttention._fused_op is None


def test_device_gate_disables_fused_op_without_launching(monkeypatch):
    sentinel = object()
    original = Mock(return_value=sentinel)
    monkeypatch.setattr(patch_qwen2vl_vision, "_ORIGINAL_FORWARD", original)
    fused_op = Mock()
    monkeypatch.delattr(Qwen2VisionAttention, "_fused_op", raising=False)
    stub_profile = SimpleNamespace(supports=lambda capability: False)
    monkeypatch.setattr(patch_qwen2vl_vision, "get_current_hardware_profile", lambda: stub_profile)

    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(_StubAttention(), "x", "cu", "cos", "sin", None)

    assert out is sentinel
    fused_op.assert_not_called()
    original.assert_called_once()
    assert Qwen2VisionAttention._fused_op is None


def test_device_gate_allows_resolution_on_supported_profile(monkeypatch):
    pytest.importorskip("vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope")
    monkeypatch.delattr(Qwen2VisionAttention, "_fused_op", raising=False)
    assert patch_qwen2vl_vision._get_fused_op() is torch.ops.vllm.vit_qkv_rope
    assert Qwen2VisionAttention._fused_op is torch.ops.vllm.vit_qkv_rope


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

    def raising_op(**kwargs):
        raise RuntimeError("boom")

    _resolve_fused_op(monkeypatch, raising_op)

    self = _StubAttention()
    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(self, "x", "cu", "cos", "sin", None)
    assert out is sentinel
    original.assert_called_once()
    # One-shot disable: the fused op is dropped from the class after failure.
    assert Qwen2VisionAttention._fused_op is None

    # Subsequent calls skip the fused path entirely and keep falling back.
    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(self, "x", "cu", "cos", "sin", None)
    assert out is sentinel
    assert original.call_count == 2


def test_fused_path_wires_qkv_outputs_into_attention(monkeypatch):
    q = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM)
    k = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM)
    v = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM)
    cos = torch.randn(SEQ, HEAD_DIM // 2)
    sin = torch.randn(SEQ, HEAD_DIM // 2)

    def fake_op(**kwargs):
        assert kwargs["qkv"].shape == (SEQ, BATCH, 3 * HEADS * HEAD_DIM)
        assert kwargs["num_q_heads"] == HEADS
        assert kwargs["num_kv_heads"] == HEADS
        assert kwargs["head_size"] == HEAD_DIM
        assert kwargs["cos"].shape == cos.shape
        assert kwargs["sin"].shape == sin.shape
        return q, k, v

    context = torch.randn(BATCH, SEQ, HEADS, HEAD_DIM)
    attn = Mock(return_value=context)
    proj_out = torch.randn(SEQ, BATCH, 4)
    proj = Mock(return_value=(proj_out, None))

    self = SimpleNamespace(
        qkv=Mock(return_value=(torch.randn(SEQ, BATCH, 3 * HEADS * HEAD_DIM), None)),
        attn=attn,
        proj=proj,
        tp_size=1,
        hidden_size_per_attention_head=HEAD_DIM,
        num_attention_heads_per_partition=HEADS,
    )
    _resolve_fused_op(monkeypatch, fake_op)

    out = patch_qwen2vl_vision._fused_qwen2_vision_attention_forward(
        self, torch.randn(SEQ, BATCH, 4), "cu", cos, sin, None
    )

    # Attention receives the [batch, seq, heads, head_dim] rotary outputs.
    attn_args = attn.call_args
    assert attn_args.kwargs["query"] is q
    assert attn_args.kwargs["key"] is k
    assert attn_args.kwargs["value"] is v
    # The context is rearranged back to [seq, batch, heads * head_dim] before proj.
    assert proj.call_args[0][0].shape == (SEQ, BATCH, HEADS * HEAD_DIM)
    assert out is proj_out
