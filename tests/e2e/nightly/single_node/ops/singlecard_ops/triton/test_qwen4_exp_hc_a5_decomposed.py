# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU golden, NPUGraph, and zero-recompilation tests for A5 decomposed TextGR."""

from __future__ import annotations

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final
from vllm_ascend.ops.triton.qwen4_exp.hc_a5_decomposed import (
    _grouped_gemma_rmsnorm_ubgamma_kernel,
    _hc_combine_final_norm_ubgamma_kernel,
    _hc_gate_mix_1d_kernel,
    _hc_silu_and_inj_1d_kernel,
    a5_decomposed_hc_combine_and_mix,
    a5_decomposed_hc_mix,
)


def _kernel_cache_count(kernel) -> int:
    return sum(len(d) for d in getattr(kernel, "device_caches", {}).values())


def _assert_triton_precision(actual: torch.Tensor, golden: torch.Tensor) -> None:
    """Enforce the Triton operator dual-gate precision threshold."""
    assert actual.shape == golden.shape and actual.dtype == golden.dtype
    if actual.dtype == torch.bfloat16:
        rtol, atol, max_abs_limit = 2.0**-6, 2.0**-6, 1.0
    elif actual.dtype == torch.float16:
        rtol, atol, max_abs_limit = 2.0**-9, 2.0**-9, 0.1
    else:
        raise AssertionError(f"Unexpected dtype for Triton precision gate: {actual.dtype}")
    actual_f32 = actual.float()
    golden_f32 = golden.float()
    assert torch.isfinite(actual_f32).all(), "Actual output contains non-finite values"
    abs_diff = (actual_f32 - golden_f32).abs()
    within_tol = abs_diff <= (atol + rtol * golden_f32.abs())
    pass_ratio = float(within_tol.float().mean().item())
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
    assert pass_ratio >= 0.99, (
        f"{actual.dtype} pass_ratio={pass_ratio:.6f} < 0.99 (rtol={rtol}, atol={atol}, max_abs={max_abs:.6f})"
    )
    assert max_abs <= max_abs_limit, (
        f"{actual.dtype} max_abs={max_abs:.6f} > {max_abs_limit} (pass_ratio={pass_ratio:.6f})"
    )


def _ref_text_gated_residual(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_gate: torch.Tensor | None,
    gamma: torch.Tensor,
    hc: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    rows, dim = x.shape
    h = dim // hc
    xf = x.float().view(rows, hc, h)
    rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn = (xf * rrms * (1.0 + gamma.float().view(1, hc, h))).view(rows, dim).to(x.dtype)
    low = torch.nn.functional.silu(torch.nn.functional.linear(xn, w_down).float() / hc).to(x.dtype)
    gate = torch.nn.functional.linear(low, w_up).float().view(rows, hc, h)
    mixed = (torch.sigmoid(gate) * xn.float().view(rows, hc, h)).sum(dim=1).div(hc).to(x.dtype)
    inj = None
    if w_gate is not None:
        inj = (2.0 * torch.sigmoid(torch.nn.functional.linear(xn, w_gate).float() / hc)).to(x.dtype)
    return mixed, inj


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Atlas A5",
)
@pytest.mark.parametrize("rows", [1, 8, 32, 256, 1024])
@pytest.mark.parametrize("use_combine", [True, False])
def test_a5_decomposed_hc_matches_cann_text_gated_residual(rows: int, use_combine: bool) -> None:
    has_cann = False
    try:
        from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
            text_gated_residual_op_builder,  # noqa: F401
        )

        has_cann = hasattr(torch.ops.cann_ops_transformer, "text_gated_residual")
    except (ImportError, AttributeError, OSError, RuntimeError):
        has_cann = False

    dev = torch.device("npu:0")
    torch.manual_seed(42)
    hc, h, r, eps = 4, 2048, 256, 1e-6
    d = hc * h
    dtype = torch.bfloat16

    w_down = (torch.randn((r, d), dtype=dtype, device=dev) * 0.02).contiguous()
    w_gate = (torch.randn((hc, d), dtype=dtype, device=dev) * 0.02).contiguous() if use_combine else None
    w_pad = torch.zeros((12, d), dtype=dtype, device=dev) if use_combine else None
    w_down_merged = torch.cat([w_down, w_gate, w_pad], dim=0).contiguous() if use_combine else w_down
    w_up = (torch.randn((d, r), dtype=dtype, device=dev) * 0.02).contiguous()
    gamma = (torch.randn((d,), dtype=torch.float32, device=dev) * 0.1).contiguous()

    res = torch.randn((rows, d), dtype=dtype, device=dev)
    blk = torch.randn((rows, h), dtype=dtype, device=dev)
    prev_inj = torch.randn((rows, hc), dtype=dtype, device=dev)

    # 1) mix() parity against PyTorch reference (and CANN when installed)
    ref_mixed, ref_inj = _ref_text_gated_residual(res, w_down, w_up, w_gate, gamma, hc, eps)
    _, got_mixed, got_inj = a5_decomposed_hc_mix(res, w_down_merged, w_up, gamma, r, hc, eps, use_combine)
    torch.npu.synchronize()
    _assert_triton_precision(got_mixed, ref_mixed)
    if use_combine:
        assert got_inj is not None and ref_inj is not None
        _assert_triton_precision(got_inj, ref_inj)
    else:
        assert got_inj is None

    # 2) combine_and_mix() parity
    ref_h = combine_final(res, blk, prev_inj, hc)
    ref_cm_mixed, ref_cm_inj = _ref_text_gated_residual(ref_h, w_down, w_up, w_gate, gamma, hc, eps)
    got_h, got_cm_mixed, got_cm_inj = a5_decomposed_hc_combine_and_mix(
        res, blk, prev_inj, w_down_merged, w_up, gamma, r, hc, eps, use_combine
    )
    torch.npu.synchronize()
    assert torch.equal(got_h, ref_h)
    _assert_triton_precision(got_cm_mixed, ref_cm_mixed)
    if use_combine:
        assert got_cm_inj is not None and ref_cm_inj is not None
        _assert_triton_precision(got_cm_inj, ref_cm_inj)
    else:
        assert got_cm_inj is None

    if has_cann:
        cann_out = torch.ops.cann_ops_transformer.text_gated_residual(
            res.unsqueeze(0), w_down, w_up, w_gate=w_gate, channels=hc, gamma=gamma, eps=eps, need_backward=False
        )
        _assert_triton_precision(got_mixed, cann_out[0].squeeze(0))
        if use_combine:
            assert got_inj is not None
            _assert_triton_precision(got_inj, cann_out[1].squeeze(0))

        cann_cm_out = torch.ops.cann_ops_transformer.text_gated_residual(
            ref_h.unsqueeze(0), w_down, w_up, w_gate=w_gate, channels=hc, gamma=gamma, eps=eps, need_backward=False
        )
        _assert_triton_precision(got_cm_mixed, cann_cm_out[0].squeeze(0))
        if use_combine:
            assert got_cm_inj is not None
            _assert_triton_precision(got_cm_inj, cann_cm_out[1].squeeze(0))


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Atlas A5",
)
def test_a5_decomposed_hc_npugraph_and_zero_serving_recompiles() -> None:
    dev = torch.device("npu:0")
    hc, h, r, eps = 4, 2048, 256, 1e-6
    d = hc * h
    dtype = torch.bfloat16

    w_down_merged = (torch.randn((272, d), dtype=dtype, device=dev) * 0.02).contiguous()
    w_up = (torch.randn((d, r), dtype=dtype, device=dev) * 0.02).contiguous()
    gamma = (torch.randn((d,), dtype=torch.float32, device=dev) * 0.1).contiguous()

    # Warmup one small (M<=16) and one large (M>16) shape to populate both gate_mix tile variants
    for m_warm in (4, 64):
        xw = torch.randn((m_warm, d), dtype=dtype, device=dev)
        bw = torch.randn((m_warm, h), dtype=dtype, device=dev)
        iw = torch.randn((m_warm, hc), dtype=dtype, device=dev)
        a5_decomposed_hc_mix(xw, w_down_merged, w_up, gamma, r, hc, eps, True)
        a5_decomposed_hc_combine_and_mix(xw, bw, iw, w_down_merged, w_up, gamma, r, hc, eps, True)
    torch.npu.synchronize()

    kernels = (
        _grouped_gemma_rmsnorm_ubgamma_kernel,
        _hc_combine_final_norm_ubgamma_kernel,
        _hc_silu_and_inj_1d_kernel,
        _hc_gate_mix_1d_kernel,
    )
    before = [_kernel_cache_count(kn) for kn in kernels]

    for m_dyn in (1, 3, 8, 16, 33, 128, 512, 982):
        xd = torch.randn((m_dyn, d), dtype=dtype, device=dev)
        bd = torch.randn((m_dyn, h), dtype=dtype, device=dev)
        id_ = torch.randn((m_dyn, hc), dtype=dtype, device=dev)
        a5_decomposed_hc_mix(xd, w_down_merged, w_up, gamma, r, hc, eps, True)
        a5_decomposed_hc_combine_and_mix(xd, bd, id_, w_down_merged, w_up, gamma, r, hc, eps, True)
    torch.npu.synchronize()

    after = [_kernel_cache_count(kn) for kn in kernels]
    assert after == before

    # NPUGraph capture and replay
    xg = torch.randn((8, d), dtype=dtype, device=dev)
    bg = torch.randn((8, h), dtype=dtype, device=dev)
    ig = torch.randn((8, hc), dtype=dtype, device=dev)
    ref_h, ref_m, ref_i = a5_decomposed_hc_combine_and_mix(xg, bg, ig, w_down_merged, w_up, gamma, r, hc, eps, True)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        out_h, out_m, out_i = a5_decomposed_hc_combine_and_mix(xg, bg, ig, w_down_merged, w_up, gamma, r, hc, eps, True)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(out_h, ref_h)
    assert torch.equal(out_m, ref_m)
    assert out_i is not None and ref_i is not None and torch.equal(out_i, ref_i)

    # NPUGraph capture and replay for use_combine=False and prev_injection=None
    w_down_only = w_down_merged[:r].contiguous()
    ref_h_nc, ref_m_nc, ref_i_nc = a5_decomposed_hc_combine_and_mix(
        xg, bg, None, w_down_only, w_up, gamma, r, hc, eps, False
    )
    assert ref_i_nc is None
    g_nc = torch.npu.NPUGraph()
    with torch.npu.graph(g_nc):
        out_h_nc, out_m_nc, out_i_nc = a5_decomposed_hc_combine_and_mix(
            xg, bg, None, w_down_only, w_up, gamma, r, hc, eps, False
        )
    g_nc.replay()
    torch.npu.synchronize()
    assert torch.equal(out_h_nc, ref_h_nc)
    assert torch.equal(out_m_nc, ref_m_nc)
    assert out_i_nc is None

    # Edge cases: empty rows (M=0), prev_injection=None (HAS_INJ=False), and
    # cross-tile parity between BLOCK=512 (M=16) and BLOCK=2048 (M=17).
    x0 = torch.empty((0, d), dtype=dtype, device=dev)
    b0 = torch.empty((0, h), dtype=dtype, device=dev)
    h0, m0, i0 = a5_decomposed_hc_combine_and_mix(x0, b0, None, w_down_merged, w_up, gamma, r, hc, eps, False)
    assert h0.shape == (0, d) and m0.shape == (0, h) and i0 is None

    x17 = torch.randn((17, d), dtype=dtype, device=dev)
    b17 = torch.randn((17, h), dtype=dtype, device=dev)
    g17 = torch.randn((17, d), dtype=dtype, device=dev)
    h_noinj, m_noinj, _ = a5_decomposed_hc_combine_and_mix(x17, b17, None, w_down_merged, w_up, gamma, r, hc, eps, True)
    ref_h_noinj = combine_final(x17, b17, None, hc)
    assert torch.equal(h_noinj, ref_h_noinj)
    assert m_noinj.shape == (17, h)
    gm16 = torch.ops.vllm.qwen4_exp_a5_gate_mix(x17[:16], g17[:16], hc)
    gm17 = torch.ops.vllm.qwen4_exp_a5_gate_mix(x17, g17, hc)
    assert torch.equal(gm16, gm17[:16])


@pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A5,
    reason="Requires Atlas A5",
)
@pytest.mark.parametrize(("dtype", "h"), [(torch.float16, 2048), (torch.bfloat16, 4096)])
def test_a5_decomposed_hc_fp16_and_max_hidden_ub_bound(dtype: torch.dtype, h: int) -> None:
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    rows, hc, r, eps = 32, 4, 256, 1e-6
    d = hc * h

    w_down = (torch.randn((r, d), dtype=dtype, device=dev) * 0.02).contiguous()
    w_gate = (torch.randn((hc, d), dtype=dtype, device=dev) * 0.02).contiguous()
    w_down_merged = torch.cat([w_down, w_gate], dim=0).contiguous()
    w_up = (torch.randn((d, r), dtype=dtype, device=dev) * 0.02).contiguous()
    gamma = (torch.randn((d,), dtype=torch.float32, device=dev) * 0.1).contiguous()
    res = torch.randn((rows, d), dtype=dtype, device=dev)
    blk = torch.randn((rows, h), dtype=dtype, device=dev)
    prev_inj = torch.randn((rows, hc), dtype=dtype, device=dev)

    ref_mixed, ref_inj = _ref_text_gated_residual(res, w_down, w_up, w_gate, gamma, hc, eps)
    _, got_mixed, got_inj = a5_decomposed_hc_mix(res, w_down_merged, w_up, gamma, r, hc, eps, True)
    ref_h = combine_final(res, blk, prev_inj, hc)
    ref_cm_mixed, ref_cm_inj = _ref_text_gated_residual(ref_h, w_down, w_up, w_gate, gamma, hc, eps)
    got_h, got_cm_mixed, got_cm_inj = a5_decomposed_hc_combine_and_mix(
        res, blk, prev_inj, w_down_merged, w_up, gamma, r, hc, eps, True
    )
    torch.npu.synchronize()

    assert got_inj is not None and ref_inj is not None
    assert got_cm_inj is not None and ref_cm_inj is not None
    _assert_triton_precision(got_mixed, ref_mixed)
    _assert_triton_precision(got_inj, ref_inj)
    assert torch.equal(got_h, ref_h)
    _assert_triton_precision(got_cm_mixed, ref_cm_mixed)
    _assert_triton_precision(got_cm_inj, ref_cm_inj)
