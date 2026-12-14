# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Focused CPU dispatch and FakeTensor tests for Atlas A5 decomposed TextGR."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.models.qwen4_exp.hc_fused as hc_fused_mod
import vllm_ascend.ops.triton.qwen4_exp.hc_a5_decomposed as hc_a5_mod
from vllm_ascend.device.hardware_profile import HardwareCapability


def _make_stub_module(
    use_combine: bool = True,
    *,
    hc_count: int = 4,
    hidden_size: int = 2048,
    lowrank: int = 256,
    dtype: torch.dtype = torch.bfloat16,
) -> hc_fused_mod.AscendTextGatedResidual:
    hyper_hidden = hc_count * hidden_size
    down_out = lowrank + hc_count if use_combine else lowrank
    down = torch.nn.Linear(hyper_hidden, down_out, bias=False, dtype=dtype)
    up = torch.nn.Linear(lowrank, hyper_hidden, bias=False, dtype=dtype)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=lowrank, rms_norm_eps=1e-6)
        self.hc_count, self.hc_lowrank, self.hidden_size, self.use_combine = hc_count, lowrank, hidden_size, use_combine
        self.pad_size = 0
        self.hc_norm = torch.nn.RMSNorm(hyper_hidden, dtype=dtype)
        setattr(self, "input_mix_weight_down_block_inject" if use_combine else "input_mix_weight_down", down)
        self.input_mix_weight_up = up

    with patch.object(hc_fused_mod.AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        mod = hc_fused_mod.AscendTextGatedResidual()
    mod._textgr_gamma = torch.ones(hyper_hidden, dtype=torch.float32)
    return mod


def test_can_use_a5_decomposed_textgr_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    x = torch.zeros((4, 8192), dtype=torch.bfloat16)
    supported = SimpleNamespace(supports=lambda cap: cap == HardwareCapability.QWEN4EXP_HC_DECOMPOSED_TEXTGR)
    unsupported = SimpleNamespace(supports=lambda cap: False)
    monkeypatch.setattr(hc_a5_mod, "get_current_hardware_profile", lambda: supported)
    monkeypatch.setattr(hc_a5_mod.envs, "VLLM_BATCH_INVARIANT", False)
    # CPU tensor rejected
    assert not hc_a5_mod.can_use_a5_decomposed_textgr(x, 4, 2048, 256)
    # Oversized hidden_size (8192 > 4096 UB guard) rejected even on NPU
    fake_npu_big = MagicMock(device=MagicMock(type="npu"), ndim=2, dtype=torch.bfloat16, shape=(4, 32768))
    assert not hc_a5_mod.can_use_a5_decomposed_textgr(fake_npu_big, 4, 8192, 256)
    # Eligible NPU tensor passes when supported, rejected on unsupported profile or batch-invariant mode
    fake_npu = MagicMock(device=MagicMock(type="npu"), ndim=2, dtype=torch.bfloat16, shape=(4, 8192))
    assert hc_a5_mod.can_use_a5_decomposed_textgr(fake_npu, 4, 2048, 256)
    monkeypatch.setattr(hc_a5_mod.envs, "VLLM_BATCH_INVARIANT", True)
    assert not hc_a5_mod.can_use_a5_decomposed_textgr(fake_npu, 4, 2048, 256)
    monkeypatch.setattr(hc_a5_mod.envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(hc_a5_mod, "get_current_hardware_profile", lambda: unsupported)
    assert not hc_a5_mod.can_use_a5_decomposed_textgr(fake_npu, 4, 2048, 256)


def test_prepare_textgr_weights_initializes_gamma_without_cann_package(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _make_stub_module(use_combine=True)
    mod._textgr_gamma = None
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    monkeypatch.setattr(hc_fused_mod, "HAS_TRITON", True)
    monkeypatch.setattr(hc_fused_mod, "supports_a5_decomposed_textgr", lambda: True)
    mod.prepare_textgr_weights()
    assert mod._textgr_enabled is True
    assert mod._cann_textgr_available is False
    assert mod._textgr_gamma is not None and mod._textgr_gamma.dtype == torch.float32


def test_prepare_textgr_weights_disables_without_cann_on_unsupported_dims(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _make_stub_module(use_combine=True, hc_count=4, hidden_size=2560, lowrank=320)
    mod._textgr_gamma = None
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    monkeypatch.setattr(hc_fused_mod, "HAS_TRITON", True)
    monkeypatch.setattr(hc_fused_mod, "supports_a5_decomposed_textgr", lambda: True)
    mod.prepare_textgr_weights()
    assert mod._cann_textgr_available is False
    assert mod._textgr_enabled is False
    assert mod._textgr_gamma is None

    x = torch.zeros((2, 10240), dtype=torch.bfloat16)
    blk = torch.ones((2, 2560), dtype=torch.bfloat16)
    # Zero logits distinguish upstream 2 * sigmoid(0) = 1.0 from combine_final straight multiply (0.0).
    inj = torch.zeros((2, 4), dtype=torch.bfloat16)
    expected = torch.ones_like(x)

    def fake_super_combine(_self, residual, block_output, injection_logits):
        scale = 2.0 * torch.sigmoid(injection_logits.float() / _self.hc_count)
        res_grouped = residual.float().unflatten(-1, (_self.hc_count, _self.hidden_size))
        updated = res_grouped + block_output.float().unsqueeze(-2) * scale.unsqueeze(-1)
        return updated.flatten(-2).to(residual.dtype)

    no_combine_final = MagicMock(side_effect=AssertionError("combine_final must not run"))
    monkeypatch.setattr(hc_fused_mod, "combine_final", no_combine_final)
    with patch.object(hc_fused_mod.AscendTextGatedResidual.__bases__[0], "combine", fake_super_combine):
        out = mod.combine(x, blk, inj)
    torch.testing.assert_close(out, expected)


def test_combine_falls_back_to_super_without_cann_when_a5_decomposed_ineligible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _make_stub_module(use_combine=True)
    mod._textgr_gamma = None
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    monkeypatch.setattr(hc_fused_mod, "HAS_TRITON", True)
    monkeypatch.setattr(hc_fused_mod, "supports_a5_decomposed_textgr", lambda: True)
    mod.prepare_textgr_weights()
    assert mod._textgr_enabled is True and mod._cann_textgr_available is False

    # CPU tensor fails _can_use_a5_decomposed at runtime, so mix() and combine() must both use super().
    x = torch.zeros((2, 8192), dtype=torch.bfloat16)
    blk = torch.ones((2, 2048), dtype=torch.bfloat16)
    inj = torch.zeros((2, 4), dtype=torch.bfloat16)
    super_mix = MagicMock(return_value=(x, blk, inj))
    super_combine = MagicMock(return_value=torch.ones_like(x))
    no_combine_final = MagicMock(side_effect=AssertionError("combine_final must not run"))
    monkeypatch.setattr(hc_fused_mod, "combine_final", no_combine_final)
    with (
        patch.object(hc_fused_mod.AscendTextGatedResidual.__bases__[0], "mix", super_mix),
        patch.object(hc_fused_mod.AscendTextGatedResidual.__bases__[0], "combine", super_combine),
    ):
        assert mod.mix(x) == (x, blk, inj)
        assert torch.equal(mod.combine(x, blk, inj), torch.ones_like(x))
    super_mix.assert_called_once()
    super_combine.assert_called_once()


@pytest.mark.parametrize("use_combine", [True, False])
def test_ascend_textgr_routes_mix_and_combine_and_mix_on_a5(
    monkeypatch: pytest.MonkeyPatch,
    use_combine: bool,
) -> None:
    mod = _make_stub_module(use_combine=use_combine)
    monkeypatch.setattr(hc_fused_mod, "HAS_TRITON", True)
    monkeypatch.setattr(hc_fused_mod, "can_use_a5_decomposed_textgr", lambda *a, **kw: True)

    fake_mix = MagicMock(return_value=("h", "m", "i" if use_combine else None))
    fake_cm = MagicMock(return_value=("h2", "m2", "i2" if use_combine else None))
    monkeypatch.setattr(hc_fused_mod, "a5_decomposed_hc_mix", fake_mix)
    monkeypatch.setattr(hc_fused_mod, "a5_decomposed_hc_combine_and_mix", fake_cm)

    x = torch.zeros((8, 8192), dtype=torch.bfloat16)
    blk = torch.zeros((8, 2048), dtype=torch.bfloat16)
    inj = torch.zeros((8, 4), dtype=torch.bfloat16)

    assert mod.mix(x) == fake_mix.return_value
    fake_mix.assert_called_once()
    assert mod.combine_and_mix(x, blk, inj) == fake_cm.return_value
    fake_cm.assert_called_once()


def test_fake_implementations_return_expected_shapes() -> None:
    x_noncontig = torch.empty((16, 8256), dtype=torch.bfloat16)[:, :8192]
    blk = torch.empty((16, 2048), dtype=torch.bfloat16)
    inj = torch.empty((16, 4), dtype=torch.bfloat16)
    gamma = torch.empty((8192,), dtype=torch.float32)
    down = torch.empty((16, 272), dtype=torch.bfloat16)

    xn_fake = hc_a5_mod._a5_grouped_gemma_rmsnorm_fake(x_noncontig, gamma, 1e-6, 4)
    assert xn_fake.shape == (16, 8192) and xn_fake.is_contiguous()
    h_out, xn = hc_a5_mod._a5_combine_final_norm_fake(x_noncontig, blk, inj, gamma, 1e-6, 4)
    assert h_out.shape == (16, 8192) and h_out.is_contiguous()
    assert xn.shape == (16, 8192) and xn.is_contiguous()
    low, inj_out = hc_a5_mod._a5_silu_and_inj_fake(down, 256, 4, True)
    assert low.shape == (16, 256) and inj_out.shape == (16, 4)
    low_no_inj, empty_inj = hc_a5_mod._a5_silu_and_inj_fake(down, 256, 4, False)
    assert low_no_inj.shape == (16, 256) and empty_inj.shape == (0, 4)
    gm_fake = hc_a5_mod._a5_gate_mix_fake(x_noncontig, x_noncontig, 4)
    assert gm_fake.shape == (16, 2048) and gm_fake.is_contiguous()


def test_combine_and_mix_validates_input_and_prepared_gamma() -> None:
    mod = _make_stub_module(use_combine=True)
    mod._textgr_gamma = None
    mod._cann_textgr_available = False
    blk = torch.zeros((2, 2048), dtype=torch.bfloat16)
    inj = torch.zeros((2, 4), dtype=torch.bfloat16)
    super_cm = MagicMock(side_effect=AssertionError("super().combine_and_mix must not run"))
    with patch.object(hc_fused_mod.AscendTextGatedResidual.__bases__[0], "combine_and_mix", super_cm):
        with pytest.raises(ValueError, match=r"\[tokens, C\*H\]"):
            mod.combine_and_mix(torch.zeros((1, 2, 8192), dtype=torch.bfloat16), blk, inj)
        with pytest.raises(ValueError, match=r"\[tokens, C\*H\]"):
            mod.combine_and_mix(torch.zeros((2, 4096), dtype=torch.bfloat16), blk, inj)
        with pytest.raises(RuntimeError, match="Prepare HC weights"):
            mod.combine_and_mix(torch.zeros((2, 8192), dtype=torch.bfloat16), blk, inj)


def test_prepare_textgr_weights_disables_without_cann_on_unsupported_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _make_stub_module(use_combine=True, dtype=torch.float32)
    mod._textgr_gamma = None
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)
    monkeypatch.setattr(hc_fused_mod, "HAS_TRITON", True)
    monkeypatch.setattr(hc_fused_mod, "supports_a5_decomposed_textgr", lambda: True)
    mod.prepare_textgr_weights()
    assert mod._cann_textgr_available is False
    assert mod._textgr_enabled is False
    assert mod._textgr_gamma is None


def test_a5_decomposed_wrappers_reject_invalid_shapes() -> None:
    x = torch.empty((4, 8192), dtype=torch.bfloat16)
    gamma = torch.empty((8192,), dtype=torch.float32)
    blk = torch.empty((4, 2048), dtype=torch.bfloat16)
    inj = torch.empty((4, 4), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="2D"):
        hc_a5_mod._a5_grouped_gemma_rmsnorm(x.unsqueeze(0), gamma, 1e-6, 4)
    with pytest.raises(ValueError, match="power of two"):
        hc_a5_mod._a5_grouped_gemma_rmsnorm(torch.empty((4, 6144), dtype=torch.bfloat16), gamma[:6144], 1e-6, 3)
    with pytest.raises(ValueError, match="per-stream hidden size"):
        hc_a5_mod._a5_grouped_gemma_rmsnorm(torch.empty((4, 1024), dtype=torch.bfloat16), gamma[:1024], 1e-6, 4)
    with pytest.raises(ValueError, match="gamma"):
        hc_a5_mod._a5_grouped_gemma_rmsnorm(x, gamma[:4096], 1e-6, 4)

    with pytest.raises(ValueError, match="block_output"):
        hc_a5_mod._a5_combine_final_norm(x, blk[:, :1024], inj, gamma, 1e-6, 4)
    with pytest.raises(ValueError, match="prev_injection"):
        hc_a5_mod._a5_combine_final_norm(x, blk, inj[:, :2], gamma, 1e-6, 4)
    with pytest.raises(ValueError, match="gamma"):
        hc_a5_mod._a5_combine_final_norm(x, blk, inj, gamma[:4096], 1e-6, 4)

    with pytest.raises(ValueError, match="2D"):
        hc_a5_mod._a5_silu_and_inj(torch.empty((1, 4, 260), dtype=torch.bfloat16), 256, 4, True)
    with pytest.raises(ValueError, match="lowrank"):
        hc_a5_mod._a5_silu_and_inj(torch.empty((4, 304), dtype=torch.bfloat16), 300, 4, True)
    with pytest.raises(ValueError, match="down_out width"):
        hc_a5_mod._a5_silu_and_inj(torch.empty((4, 256), dtype=torch.bfloat16), 256, 4, True)
    with pytest.raises(ValueError, match="down_out width"):
        hc_a5_mod._a5_silu_and_inj(torch.empty((4, 128), dtype=torch.bfloat16), 256, 4, False)

    with pytest.raises(ValueError, match="gate shape"):
        hc_a5_mod._a5_gate_mix(x, x[:, :4096], 4)
    with pytest.raises(ValueError, match="per-stream hidden size"):
        small = torch.empty((4, 1024), dtype=torch.bfloat16)
        hc_a5_mod._a5_gate_mix(small, small, 4)
