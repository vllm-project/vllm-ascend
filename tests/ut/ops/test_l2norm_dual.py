# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Tests for l2norm_fwd_dual (q and k normalized in one launch; MBLOCK rows
# per program, mask elided when M is divisible by MBLOCK).

import pytest
import torch

from vllm_ascend.ops.triton.fla.l2norm import l2norm_fwd, l2norm_fwd_dual

DEVICE = "npu"
pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU (triton-ascend backend)",
)


@pytest.fixture(autouse=True)
def _init_device_properties():
    # get_vectorcore_num requires device properties to be initialized (a
    # full vLLM process does this at startup; standalone pytest does not).
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()


def _make(M, D, dtype, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    xq = torch.randn(M, D, generator=g, dtype=torch.float32).to(dtype=dtype, device=DEVICE)
    xk = torch.randn(M, D, generator=g, dtype=torch.float32).to(dtype=dtype, device=DEVICE)
    return xq, xk


# D is limited to the NPU-validated range: at D = 256 the [128, 256] fp32 tile
# exceeds the 910B4 uniform-buffer limit for this dual kernel (triton-ascend
# "ub overflow" compile error); production GDN uses head_dim = 32.
@pytest.mark.parametrize("M", [127, 128, 129, 3000, 8192])
@pytest.mark.parametrize("D", [32, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_dual_matches_stock_per_tensor(M, D, dtype):
    xq, xk = _make(M, D, dtype)
    yq, yk = l2norm_fwd_dual(xq, xk)
    ref_q = l2norm_fwd(xq)
    ref_k = l2norm_fwd(xk)
    assert yq.shape == ref_q.shape == xq.shape
    assert torch.equal(yq, ref_q), "dual must be bit-exact with l2norm_fwd on q"
    assert torch.equal(yk, ref_k), "dual must be bit-exact with l2norm_fwd on k"


@pytest.mark.parametrize("M", [510, 512])
def test_dual_non_contiguous_inputs(M):
    # Row stride 2N (a strided slice): reshape() alone keeps a strided view,
    # so the wrapper must make the flattened operands contiguous before the
    # kernel reads them as contiguous rows.
    base_q, base_k = _make(2 * M, 64, torch.float32)
    xq, xk = base_q[::2], base_k[::2]
    assert xq.shape == (M, 64) and not xq.is_contiguous()
    assert xk.shape == (M, 64) and not xk.is_contiguous()
    yq, yk = l2norm_fwd_dual(xq, xk)
    assert torch.equal(yq, l2norm_fwd(xq.contiguous()))
    assert torch.equal(yk, l2norm_fwd(xk.contiguous()))


def test_dual_torch_reference():
    xq, xk = _make(3000, 64, torch.float32)
    yq, yk = l2norm_fwd_dual(xq, xk, eps=1e-6)
    # L2 norm = x / sqrt(sum(x^2) + eps)  (the kernel reduces over the FULL
    # row, i.e. sum, not mean).
    ref_q = xq * torch.rsqrt(xq.pow(2).sum(-1, keepdim=True) + 1e-6)
    ref_k = xk * torch.rsqrt(xk.pow(2).sum(-1, keepdim=True) + 1e-6)
    assert torch.allclose(yq, ref_q, atol=1e-5)
    assert torch.allclose(yk, ref_k, atol=1e-5)


def test_dual_rejects_shape_mismatch():
    xq = torch.randn(128, 64, dtype=torch.bfloat16, device=DEVICE)
    xk = torch.randn(129, 64, dtype=torch.bfloat16, device=DEVICE)
    with pytest.raises(ValueError):
        l2norm_fwd_dual(xq, xk)


def test_dual_preserves_higher_dims():
    g = torch.Generator(device="cpu").manual_seed(3)
    xq = torch.randn(1, 512, 16, 32, generator=g, dtype=torch.float32).to(dtype=torch.bfloat16, device=DEVICE)
    xk = torch.randn(1, 512, 16, 32, generator=g, dtype=torch.float32).to(dtype=torch.bfloat16, device=DEVICE)
    yq, yk = l2norm_fwd_dual(xq, xk)
    assert yq.shape == xq.shape and yk.shape == xk.shape
    assert torch.equal(yq, l2norm_fwd(xq))
    assert torch.equal(yk, l2norm_fwd(xk))
