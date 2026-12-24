# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for Qwen4Exp HyperConnection A3 CV-fusion adaptation and weight lifecycle."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp import hc_fused
from vllm_ascend.ops.triton.qwen4_exp import hc_cv_fusion


class _StubLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=dtype), requires_grad=False)
        self.skip_weight_nz_conversion = False


class _StubNorm(nn.Module):
    def __init__(self, dim: int, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, dtype=dtype), requires_grad=False)


def _make_stub_hc_module(
    *, use_combine: bool = True, norm_dim: int = 8192, dtype: torch.dtype = torch.bfloat16
) -> hc_fused.AscendTextGatedResidual:
    mod = hc_fused.AscendTextGatedResidual.__new__(hc_fused.AscendTextGatedResidual)
    nn.Module.__init__(mod)
    mod.config = SimpleNamespace(hc_lowrank=256, rms_norm_eps=1e-6, hc_per_branch_norm=True)
    mod.hc_count = 4
    mod.hidden_size = 2048
    assert mod.hyper_hidden_size == 8192
    mod.use_combine = use_combine
    mod._textgr_enabled = True
    mod._hc_cv_enabled = True
    mod._textgr_gamma = None
    mod._textgr_down = None
    mod._textgr_up = None
    mod._textgr_gate = None
    mod._textgr_nz_down = None
    mod._textgr_nz_up = None
    mod._clear_hc_cv_weights()

    mod.hc_norm = _StubNorm(norm_dim, dtype=dtype)
    if use_combine:
        mod.input_mix_weight_down_block_inject = _StubLinear(260, 8192, dtype=dtype)
        mod.input_mix_weight_down_block_inject.skip_weight_nz_conversion = True
    else:
        mod.input_mix_weight_down = _StubLinear(256, 8192, dtype=dtype)
        mod.input_mix_weight_down.skip_weight_nz_conversion = True
    mod.input_mix_weight_up = _StubLinear(8192, 256, dtype=dtype)
    mod.input_mix_weight_up.skip_weight_nz_conversion = True
    return mod


def test_interleave_up_weight_channel_mapping():
    torch.manual_seed(0)
    w_up = torch.randn(8192, 256, dtype=torch.bfloat16)
    for bn_c in (64, 128):
        interleaved = hc_cv_fusion.interleave_up_weight(w_up, bn_c=bn_c)
        assert interleaved.shape == (8192, 256)
        assert interleaved.is_contiguous()
        num_cb = 2048 // bn_c
        reshaped = interleaved.view(num_cb, 4, bn_c, 256)
        for cb in range(num_cb):
            for ch in range(4):
                col_start = ch * 2048 + cb * bn_c
                torch.testing.assert_close(
                    reshaped[cb, ch],
                    w_up[col_start : col_start + bn_c],
                    rtol=0.0,
                    atol=0.0,
                )


@pytest.mark.parametrize("use_combine", [True, False])
@pytest.mark.parametrize("norm_dim", [2048, 8192])
def test_native_bf16_weight_prep_decoupled_from_vendor_ext_and_reload_safe(monkeypatch, use_combine, norm_dim):
    """Native BF16 HC weights prepare cleanly on A3 without cann_ops_transformer and preserve data_ptr on reload."""
    fake_torch_npu = SimpleNamespace(
        npu_format_cast=lambda t, fmt: t.clone(),
        get_npu_format=lambda t: hc_fused.ACL_FORMAT_FRACTAL_NZ,
    )
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)
    monkeypatch.setattr(hc_fused, "CANN_EXT_AVAILABLE", True)
    monkeypatch.setattr(hc_fused, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.delenv("VLLM_ASCEND_QWEN4_HC_CV_FUSION", raising=False)

    mod = _make_stub_hc_module(use_combine=use_combine, norm_dim=norm_dim, dtype=torch.bfloat16)

    # Simulate an open-source native BF16 environment without cann_ops_transformer installed.
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", None)

    class _FakeNpuCheckModule(hc_fused.AscendTextGatedResidual):
        pass

    # Exercise prepare_textgr_weights failure followed by prepare_hc_cv_weights on simulated NPU tensors.
    mod.prepare_textgr_weights()
    assert mod._textgr_enabled is False

    # Patch device check locally on CPU tensor via monkeypatching _hc_cv_fusion_supported and device.type view.
    orig_device = torch.Tensor.device
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: SimpleNamespace(type="npu")))
    monkeypatch.setattr(hc_fused, "prewarm_hc_cv_arenas", lambda ref: None)

    wrapper = nn.Sequential(mod)
    hc_fused.prepare_model_textgr_weights(wrapper)
    assert mod._hc_cv_scale is not None
    assert mod._hc_cv_down_nd.shape == (288, 8192)
    assert mod._hc_cv_dt_nz.shape == (8192, 288)
    assert mod._hc_cv_ut_nd.shape == (256, 8192)
    assert mod._hc_cv_u_int32.shape == (8192, 256)
    assert mod._hc_cv_u_int128.shape == (8192, 256)
    # Redundant TextGR NZ copies must be skipped to save ~720 MB HBM across 84 modules.
    assert mod._textgr_nz_down is None and mod._textgr_nz_up is None

    ptrs_before = (
        mod._hc_cv_scale.data_ptr(),
        mod._hc_cv_down_nd.data_ptr(),
        mod._hc_cv_dt_nz.data_ptr(),
        mod._hc_cv_ut_nd.data_ptr(),
        mod._hc_cv_ut_nz.data_ptr(),
        mod._hc_cv_u_int32.data_ptr(),
        mod._hc_cv_u_int128.data_ptr(),
    )

    # Simulate Level-2 sleep weight reload with fresh parameter values.
    mod.hc_norm.weight.data.normal_()
    mod.input_mix_weight_up.weight.data.normal_()
    assert mod.prepare_hc_cv_weights() is True
    ptrs_after = (
        mod._hc_cv_scale.data_ptr(),
        mod._hc_cv_down_nd.data_ptr(),
        mod._hc_cv_dt_nz.data_ptr(),
        mod._hc_cv_ut_nd.data_ptr(),
        mod._hc_cv_ut_nz.data_ptr(),
        mod._hc_cv_u_int32.data_ptr(),
        mod._hc_cv_u_int128.data_ptr(),
    )
    assert ptrs_after == ptrs_before
    monkeypatch.setattr(torch.Tensor, "device", orig_device)


def test_hc_cv_custom_op_cpu_fallback_live_row_padding_and_empty_shard():
    """Verify custom_op registration, empty TP shard (n=0), and ACLGraph padded rows (b.shape[0] < x.shape[0])."""
    torch.manual_seed(42)
    mod = _make_stub_hc_module(use_combine=True, norm_dim=8192, dtype=torch.bfloat16)
    gamma = mod.hc_norm.weight.detach().float().contiguous()
    scale = (1.0 + gamma).contiguous()
    raw_down = mod._merged_textgr_down()
    down_nd = torch.nn.functional.pad(raw_down, (0, 0, 0, 288 - raw_down.shape[0])).clone().contiguous()
    dt_nz = down_nd.t()
    up_nd = mod.input_mix_weight_up.weight.detach().clone().contiguous()
    ut_nd = up_nd.t()
    ut_nz = ut_nd.contiguous()
    u_int32 = hc_cv_fusion.interleave_up_weight(up_nd, 64)
    u_int128 = hc_cv_fusion.interleave_up_weight(up_nd, 128)

    # 1) Empty token shard under HC sequence parallelism (M_local == 0).
    x_empty = torch.empty((0, 8192), dtype=torch.bfloat16)
    x_ret, out_empty, inj_empty = hc_cv_fusion.hc_cv_op(
        x_empty, None, None, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, True, gamma
    )
    assert x_ret.shape == (0, 8192)
    assert out_empty.shape == (0, 2048)
    assert inj_empty.shape == (0, 4)

    # 2) ACLGraph padded batch where live block rows (5) < padded residual rows (8).
    x = torch.randn(8, 8192, dtype=torch.bfloat16)
    x_ref = x.clone()
    block_live = torch.randn(5, 2048, dtype=torch.bfloat16)
    inj_live = torch.sigmoid(torch.randn(5, 4, dtype=torch.float32)).mul(2.0).to(torch.bfloat16)

    _, out, inj = hc_cv_fusion.hc_cv_op(
        x, block_live, inj_live, scale, down_nd, dt_nz, ut_nd, ut_nz, u_int32, u_int128, True, gamma
    )
    assert out.shape == (8, 2048)
    assert inj.shape == (8, 4)
    # Padded tail rows [5:8] of residual x must remain untouched!
    torch.testing.assert_close(x[5:], x_ref[5:], rtol=0.0, atol=0.0)
    assert not torch.equal(x[:5], x_ref[:5])


def test_prefill_macro_window_slices_16k_without_copy(monkeypatch):
    """Verify >8192 token batches (e.g. 16K / 128K) slice into zero-copy 8192-row windows."""
    recorded_windows: list[tuple[int, int, bool]] = []

    def _stub_window(x, b, i, scale, dt_nz, u_int128, ar, write_inj=True, out=None, inj_out=None):
        n = x.shape[0]
        b_rows = 0 if b is None else b.shape[0]
        recorded_windows.append((n, b_rows, out is not None))
        out.fill_(1.25)
        if write_inj and inj_out is not None:
            inj_out.fill_(0.5)
        return x, out, inj_out

    monkeypatch.setattr(hc_cv_fusion, "_prefill_window_run", _stub_window)
    x = torch.zeros((16384, 8192), dtype=torch.bfloat16)
    b = torch.zeros((10000, 2048), dtype=torch.bfloat16)
    i = torch.zeros((10000, 4), dtype=torch.bfloat16)
    dummy = torch.zeros((1,), dtype=torch.bfloat16)

    _, out, inj = hc_cv_fusion.prefill_cv_any_length(x, b, i, dummy, dummy, dummy, SimpleNamespace(), write_inj=True)
    assert recorded_windows == [(8192, 8192, True), (8192, 1808, True)]
    assert out.shape == (16384, 2048) and torch.all(out == 1.25)
    assert inj.shape == (16384, 4) and torch.all(inj == 0.5)


def test_env_var_disables_hc_cv_fusion(monkeypatch):
    monkeypatch.setenv("VLLM_ASCEND_QWEN4_HC_CV_FUSION", "0")
    monkeypatch.setattr(hc_fused, "CANN_EXT_AVAILABLE", True)
    monkeypatch.setattr(hc_fused, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    assert hc_fused._hc_cv_fusion_supported() is False
