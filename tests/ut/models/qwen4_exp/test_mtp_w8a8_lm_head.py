# SPDX-License-Identifier: Apache-2.0
"""Unit tests for opt-in MTP-only W8A8 FRACTAL_NZ lm_head in AscendQwen4ExpMTP."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.models.qwen4_exp import mtp as mtp_module


def _make_fake_mtp(weight: torch.Tensor, org_vocab_size: int | None = None):
    model = mtp_module.AscendQwen4ExpMTP.__new__(mtp_module.AscendQwen4ExpMTP)
    model.lm_head = SimpleNamespace(weight=weight, bias=None, tp_size=1)
    model.logits_processor = SimpleNamespace(
        scale=1.0,
        soft_cap=None,
        org_vocab_size=org_vocab_size if org_vocab_size is not None else weight.shape[0],
    )
    return model


def test_fake_impl_preserves_shape_and_bf16_dtype():
    with FakeTensorMode():
        hidden = torch.empty((4, 2048), dtype=torch.bfloat16)
        weight_nz = torch.empty((2048, 248320), dtype=torch.int8)
        scale_f32 = torch.empty((248320,), dtype=torch.float32)
        out = mtp_module._qwen4_exp_mtp_w8a8_lm_head_fake(hidden, weight_nz, scale_f32)
        assert out.shape == (4, 248320)
        assert out.dtype == torch.bfloat16


def test_disabled_by_default_falls_back_to_super(monkeypatch):
    weight = torch.randn((32, 16), dtype=torch.bfloat16)
    model = _make_fake_mtp(weight)
    expected = torch.randn((2, 32), dtype=torch.bfloat16)
    monkeypatch.setattr(mtp_module, "_is_mtp_w8a8_lm_head_enabled", lambda: False)
    super_mock = MagicMock(return_value=expected)
    monkeypatch.setattr(mtp_module.upstream_mtp.Qwen4ExpMTP, "compute_logits", super_mock)

    hidden = torch.randn((2, 16), dtype=torch.bfloat16)
    assert model.compute_logits(hidden) is expected
    super_mock.assert_called_once_with(hidden)


def test_opt_in_quantizes_readonly_handles_rebind_and_slices_vocab(monkeypatch):
    w1 = torch.randn((32, 16), dtype=torch.bfloat16)
    w2 = torch.randn((32, 16), dtype=torch.bfloat16)
    w1_copy = w1.clone()
    model = _make_fake_mtp(w1, org_vocab_size=30)

    monkeypatch.setattr(mtp_module, "_is_mtp_w8a8_lm_head_enabled", lambda: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)

    # Simulate NPU device check & quantization without requiring NPU hardware
    quant_calls: list[int] = []

    def fake_quant(w: torch.Tensor):
        quant_calls.append(w.data_ptr())
        return torch.zeros((w.shape[1], w.shape[0]), dtype=torch.int8), torch.ones((w.shape[0],), dtype=torch.float32)

    monkeypatch.setattr(mtp_module, "_quantize_mtp_lm_head_w8a8_nz", fake_quant)

    # Fake device.type == "npu" check by patching _ensure_w8a8_lm_head weight device proxy isn't needed
    # if we test _quantize_mtp_lm_head_w8a8_nz directly and patch weight via a thin tensor subclass.
    class _FakeNpuDevice:
        type = "npu"

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return _FakeNpuDevice()

    nw1 = w1.as_subclass(_FakeNpuTensor)
    nw2 = w2.as_subclass(_FakeNpuTensor)
    model.lm_head.weight = nw1

    raw_logits = torch.randn((2, 32), dtype=torch.bfloat16)
    op_mock = MagicMock(return_value=raw_logits)
    monkeypatch.setattr(torch.ops.vllm, "qwen4_exp_mtp_w8a8_lm_head", op_mock)

    hidden = torch.randn((2, 16), dtype=torch.bfloat16)
    got = model.compute_logits(hidden)
    assert got is not None and got.shape == (2, 30)
    torch.testing.assert_close(got, raw_logits[:, :30])
    assert quant_calls == [nw1.data_ptr()]
    # Original BF16 target/shared weight must remain completely untouched
    torch.testing.assert_close(w1, w1_copy)

    # Second call reuses cached quantized weight
    model.compute_logits(hidden)
    assert len(quant_calls) == 1

    # Rebinding draft.lm_head to target.lm_head triggers re-quantization from new src_ptr
    model.lm_head.weight = nw2
    model.compute_logits(hidden)
    assert quant_calls == [nw1.data_ptr(), nw2.data_ptr()]


def test_skips_during_graph_capture_and_ineligible_configs(monkeypatch):
    w = torch.randn((32, 16), dtype=torch.bfloat16)

    class _FakeNpuDevice:
        type = "npu"

    class _FakeNpuTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return _FakeNpuDevice()

    model = _make_fake_mtp(w.as_subclass(_FakeNpuTensor))
    monkeypatch.setattr(mtp_module, "_is_mtp_w8a8_lm_head_enabled", lambda: True)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert model._ensure_w8a8_lm_head() is None

    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    model.lm_head.tp_size = 2
    assert model._ensure_w8a8_lm_head() is None
    model.lm_head.tp_size = 1
    model.lm_head.bias = torch.zeros((32,), dtype=torch.bfloat16)
    assert model._ensure_w8a8_lm_head() is None
    model.lm_head.bias = None
    model.logits_processor.soft_cap = 30.0
    assert model._ensure_w8a8_lm_head() is None


def test_quantize_mtp_lm_head_w8a8_nz_math(monkeypatch):
    monkeypatch.setattr(mtp_module.torch_npu, "npu_format_cast", lambda t, fmt: t)
    monkeypatch.setattr(mtp_module.torch_npu, "get_npu_format", lambda t: 29)
    w = torch.randn((64, 16), dtype=torch.bfloat16)
    pair = mtp_module._quantize_mtp_lm_head_w8a8_nz(w)
    assert pair is not None
    w_i8_kn, s_f32 = pair
    assert w_i8_kn.shape == (16, 64) and w_i8_kn.dtype == torch.int8
    assert s_f32.shape == (64,) and s_f32.dtype == torch.float32
    recon = w_i8_kn.t().float() * s_f32.unsqueeze(-1)
    assert torch.nn.functional.cosine_similarity(w.float().flatten(), recon.flatten(), dim=0).item() > 0.9999
