# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Regression tests for the raw-pointer (stride-blind) indexing of
# recompute_w_u_fwd_kernel: non-contiguous k/v inputs must produce exactly the
# same w/u as their contiguous equivalents.  Before the guard in
# recompute_w_u_fwd, a non-contiguous v (physical [B, H, T, V] main order, as
# produced by the GDN prefill pipeline, e.g. `v.to(bf16).transpose(1, 2)` in
# ops/triton/fla/chunk.py) silently corrupted u.
#
# Input layout contract (as used by the production caller in chunk.py):
#   k:  [B, T, Hg, K]   v:  [B, T, H, V]   (logical; may be non-contiguous)
#   beta: [B, T, H]     (the wrapper transposes it to head-major internally)
#   g_cumsum: [B, H, T] (head-major; chunk.py passes `g.transpose(1, 2)`)
#   A:  [B, T, H, BT]   (lower-triangular *within each BT chunk window*)
# g is kept fp32 here: g's dtype is orthogonal to the k/v contiguity guard
# under test, and some triton-ascend builds reject bf16 in the kernel's
# `tl.exp` load (dtype_guard) independent of this change.

import pytest
import torch

from vllm_ascend.ops.triton.fla.wy_fast import recompute_w_u_fwd

BT = 64
DEVICE = "npu" if (hasattr(torch, "npu") and torch.npu.is_available()) else "cpu"


def _make_inputs(T, Hg, H, K, V, dtype, cu_seqlens, k_nc=False, v_nc=False):
    """B=1 packed-varlen inputs, the shapes the GDN pipeline passes in.

    k_nc / v_nc build the tensor with a transposed physical layout (main
    order over the head axis), i.e. non-contiguous in the logical
    [B, T, H, D] layout the kernel indexes with raw pointers.
    """
    g = torch.Generator(device="cpu").manual_seed(0)
    if k_nc:
        k = torch.randn(1, Hg, T, K, generator=g, dtype=torch.float32).to(
            dtype=dtype, device=DEVICE
        ).permute(0, 2, 1, 3)
    else:
        k = torch.randn(1, T, Hg, K, generator=g, dtype=torch.float32).to(dtype=dtype, device=DEVICE)
    if v_nc:
        v = torch.randn(1, H, T, V, generator=g, dtype=torch.float32).to(
            dtype=dtype, device=DEVICE
        ).permute(0, 2, 1, 3)
    else:
        v = torch.randn(1, T, H, V, generator=g, dtype=torch.float32).to(dtype=dtype, device=DEVICE)
    # T-major, as the wrapper receives it (it transposes to head-major itself).
    beta = torch.rand(1, T, H, generator=g, dtype=torch.float32).to(dtype=dtype, device=DEVICE)
    # Head-major, fp32 (see module docstring for the dtype rationale).
    g_cumsum = -torch.rand(1, H, T, generator=g, dtype=torch.float32).to(dtype=torch.float32, device=DEVICE)
    # A as produced by solve_tril: lower-triangular over the *chunk window*,
    # i.e. row t (chunk c = t // BT, local r = t % BT) keeps columns s <= r.
    A_local = torch.randn(1, T, H, BT, generator=g, dtype=torch.float32)
    r = torch.arange(T) % BT
    s = torch.arange(BT)
    A_mask = (s[None, :] <= r[:, None]).to(A_local.dtype)
    A = (A_local * A_mask[None, :, None, :]).to(dtype=dtype, device=DEVICE)
    cu = torch.tensor(cu_seqlens, dtype=torch.int64, device=DEVICE)
    return k, v, beta, g_cumsum, A, cu


# (T, Hg, H, K, V, cu_seqlens): single/multi chunk, GQA (Hg < H) and
# Hg == H, production head dims Dk = Dv = 32, and multi-segment varlen.
GEOMS = [
    (BT, 2, 4, BT, BT, [0, BT]),
    (3 * BT, 2, 4, BT, BT, [0, 3 * BT]),
    (2 * BT, 8, 8, 32, 32, [0, 2 * BT]),
    (3 * BT, 2, 4, BT, BT, [0, BT, 3 * BT]),
]
# Every layout with at least one of k/v non-contiguous.
LAYOUTS = [(False, True), (True, False), (True, True)]


@pytest.mark.parametrize("T,Hg,H,K,V,cu", GEOMS)
@pytest.mark.parametrize("k_nc,v_nc", LAYOUTS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_noncontiguous_matches_contiguous(T, Hg, H, K, V, cu, k_nc, v_nc, dtype):
    """Same values, different strides -> identical w/u (bitwise).

    The fixed wrapper makes k/v contiguous at the entry, so both calls feed
    the kernel byte-identical inputs.  Without the guard, the output of the
    non-contiguous call differs (triton-ascend observed u cos 0.07-0.90;
    which of w/u is affected depends on which input was non-contiguous).
    """
    k, v, beta, g_cumsum, A, cu_t = _make_inputs(T, Hg, H, K, V, dtype, cu, k_nc, v_nc)
    assert k_nc == (not k.is_contiguous())
    assert v_nc == (not v.is_contiguous())

    w_nc, u_nc = recompute_w_u_fwd(k, v, beta, g_cumsum, A, cu_seqlens=cu_t)
    w_c, u_c = recompute_w_u_fwd(k.contiguous(), v.contiguous(), beta, g_cumsum, A, cu_seqlens=cu_t)

    assert torch.equal(w_nc, w_c)
    assert torch.equal(u_nc, u_c)


@pytest.mark.parametrize("Hg,H,K,V", [(2, 4, BT, BT), (8, 8, 32, 32)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_noncontiguous_v_matches_torch_reference(Hg, H, K, V, dtype):
    """Single-chunk (T == BT) cross-check against an fp32 torch reference,
    computed from the stored (dtype-quantized) inputs.

    With A lower-triangular the WY decomposition reduces to
        u[t, h, :] = sum_{s <= t} A[t, h, s] * v[s, h, :] * beta[t=s, h]
        w[t, h, :] = sum_{s <= t} A[t, h, s] * k[s, h // (H // Hg), :]
                                   * beta[s, h] * exp(g[h, s])
    (beta is T-major [B, T, H]; g is head-major [B, H, T] — the production
    layout contract documented in the module docstring.)
    """
    T = BT
    k, v_nc, beta, g_cumsum, A, cu = _make_inputs(T, Hg, H, K, V, dtype, [0, BT], v_nc=True)
    assert not v_nc.is_contiguous()
    w, u = recompute_w_u_fwd(k, v_nc, beta, g_cumsum, A, cu_seqlens=cu)

    kc = k.float().cpu()
    vc = v_nc.float().cpu()
    b = beta.float().cpu()          # (B, T, H)
    gc = g_cumsum.float().cpu()     # (B, H, T)
    ac = A.float().cpu()            # (B, T, H, BT)

    vb = vc * b[:, :, :, None]
    u_ref = torch.einsum("bths,bshv->bthv", ac, vb)

    hg = torch.arange(H) // (H // Hg)
    kg = kc[:, :, hg, :] * b[:, :, :, None] * torch.exp(gc).permute(0, 2, 1)[:, :, :, None]
    w_ref = torch.einsum("bths,bshk->bthk", ac, kg)

    if dtype == torch.float32:
        atol, rtol = 1e-4, 1e-4
    else:
        # The kernel stores u/w in the input dtype, so bf16 output rounding
        # dominates (measured max |diff| ~1.6e-2 for these magnitudes).
        atol, rtol = 0.05, 0.02
    assert torch.allclose(u.float().cpu(), u_ref, atol=atol, rtol=rtol)
    assert torch.allclose(w.float().cpu(), w_ref, atol=atol, rtol=rtol)
