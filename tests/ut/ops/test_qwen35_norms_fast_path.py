# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Tests for the q/k head-norm fast path (_fast_rms_norm) registered in
# patch_qwen3_5: it must implement GemmaRMSNorm math, rms(x) * (1 + w.float())
# with the offset applied in fp32, via the CANN npu_rms_norm kernel, and its
# internal fallback must match the torch reference exactly.

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU (triton-ascend backend / torch_npu)",
)

D = 64
EPS = 1e-6
DEVICE = "npu"


def _fast():
    from vllm_ascend.patch.worker.patch_qwen3_5 import _fast_rms_norm

    if _fast_rms_norm is None:
        pytest.skip("fast path not available (torch_npu / npu_rms_norm missing)")
    return _fast_rms_norm


def test_matches_gemma_rmsnorm_math_bf16():
    fast = _fast()
    g = torch.Generator(device="cpu").manual_seed(0)
    w = (torch.rand(D, generator=g) - 0.5).to(dtype=torch.bfloat16, device=DEVICE)
    M, H = 1024, 16
    x = torch.randn(M, H, D, generator=g, dtype=torch.float32).to(dtype=torch.bfloat16, device=DEVICE)
    out = fast(x, w, EPS)
    # GemmaRMSNorm math: rms(x) * (1 + w.float()), fp32 reduction (the
    # reference the module-level docstring documents for this op).
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).to(x.dtype)
    assert out.shape == x.shape
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)


def test_matches_gemma_rmsnorm_math_fp32():
    fast = _fast()
    g = torch.Generator(device="cpu").manual_seed(1)
    w = (torch.rand(D, generator=g) - 0.5).to(dtype=torch.float32, device=DEVICE)
    x = torch.randn(512, 8, D, generator=g, dtype=torch.float32).to(DEVICE)
    out = fast(x, w, EPS)
    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_internal_fallback_on_npu_error(monkeypatch):
    fast = _fast()
    import torch_npu

    def _boom(*a, **k):
        raise RuntimeError("simulated npu_rms_norm failure")

    monkeypatch.setattr(torch_npu, "npu_rms_norm", _boom)
    g = torch.Generator(device="cpu").manual_seed(2)
    w = (torch.rand(D, generator=g) - 0.5).to(dtype=torch.bfloat16, device=DEVICE)
    x = torch.randn(64, 4, D, generator=g, dtype=torch.float32).to(dtype=torch.bfloat16, device=DEVICE)
    out = fast(x, w, EPS)
    xf = x.float()
    ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())).to(x.dtype)
    assert torch.equal(out, ref), "internal fallback must equal the torch reference exactly"


def test_preserves_fp32_weight_offset_bf16():
    # A BF16 delta of 2**-8 gives (1 + w) = 1.00390625, which rounds back to
    # 1.0 in bf16. GemmaRMSNorm applies the offset in fp32, so the fast path
    # must follow the shifted reference, not the unshifted one.
    fast = _fast()
    g = torch.Generator(device="cpu").manual_seed(3)
    w = torch.full((D,), 2.0**-8, dtype=torch.bfloat16, device=DEVICE)
    x = torch.randn(8192, 16, D, generator=g, dtype=torch.float32).to(dtype=torch.bfloat16, device=DEVICE)
    out = fast(x, w, EPS)
    xf = x.float()
    unshifted = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
    ref = (unshifted * (1.0 + w.float())).to(x.dtype)
    err_ref = (out.float() - ref.float()).abs().mean()
    err_unshifted = (out.float() - unshifted.to(x.dtype).float()).abs().mean()
    assert err_ref < 0.5 * err_unshifted, (err_ref, err_unshifted)
