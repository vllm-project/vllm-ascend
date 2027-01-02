# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Tests for the chunk-parallel variant of chunk_fwd_o (grid (T // BT,
# H // G) with an inner head-group loop, instead of the stock
# (cdiv(V, BV), N * H) grid that serializes all NT chunks per head).
#
# Gate contract (see the wrapper): B == 1, cu_seqlens is None,
# T % BT == 0, K * V <= 4096, H % 4 == 0, Hg == H. The fast path must be
# bit-exact with the stock kernel on in-domain inputs; out-of-gate shapes
# must fall back to the stock kernel and keep working.

import pytest
import torch
from vllm.triton_utils import triton

from vllm_ascend.ops.triton.fla.chunk_o import chunk_fwd_kernel_o, chunk_fwd_o

DEVICE = "npu"
pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU (triton-ascend backend)",
)

BT = 64
H = 128
K = 32
V = 32
DTYPE = torch.bfloat16
SCALE = 32**-0.5


def _make(T, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(1, T, H, K, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    k = torch.randn(1, T, H, K, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    v = torch.randn(1, T, H, V, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    NT = T // BT
    h = torch.randn(1, NT, H, K, V, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    # Non-increasing per-chunk cumsum (log-decay style), T-major [1, T, H].
    glog = -torch.rand(1, T, H, generator=g, dtype=torch.float32).to(dtype=torch.float32, device=DEVICE)
    return q, k, v, h, glog


def _stock(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    glog: torch.Tensor,
    scale: float = SCALE,
) -> torch.Tensor:
    """Replicate the wrapper's stock launch (BK = BV = 128, warps 4)."""
    B: int = q.shape[0]
    T: int = q.shape[1]
    Hg: int = q.shape[2]
    K_: int = q.shape[3]
    V_: int = v.shape[-1]
    H_: int = v.shape[-2]
    o = torch.empty_like(v)
    g = glog.transpose(1, 2).contiguous()

    def grid(meta):
        return (triton.cdiv(V_, meta["BV"]), B * H_)

    chunk_fwd_kernel_o[grid](
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=None,
        chunk_offsets=None,
        scale=scale,
        T=T,
        H=H_,
        Hg=Hg,
        K=K_,
        V=V_,
        BT=BT,
        BK=128,
        BV=128,
        num_warps=4,
        num_stages=2,
    )
    return o


@pytest.mark.parametrize("T", [1024, 2048, 4096])
def test_fast_path_bit_exact_vs_stock(T):
    q, k, v, h, glog = _make(T)
    fast = chunk_fwd_o(q, k, v, h, glog, scale=SCALE)
    stock = _stock(q, k, v, h, glog)
    assert fast.shape == stock.shape == (1, T, H, V)
    assert torch.equal(fast, stock), "fast path must be bit-exact with the stock kernel"


def test_gate_fallback_unaligned_T():
    # T = 1000: T % 64 != 0 -> stock path (its boundary checks handle it).
    T = 1000
    q = torch.randn(1, T, H, K, dtype=DTYPE, device=DEVICE)
    k = torch.randn(1, T, H, K, dtype=DTYPE, device=DEVICE)
    v = torch.randn(1, T, H, V, dtype=DTYPE, device=DEVICE)
    NT = (T + BT - 1) // BT
    h = torch.randn(1, NT, H, K, V, dtype=DTYPE, device=DEVICE)
    glog = -torch.rand(1, T, H, dtype=torch.float32, device=DEVICE)
    fast = chunk_fwd_o(q, k, v, h, glog, scale=SCALE)
    assert torch.equal(fast, _stock(q, k, v, h, glog))


def test_gate_fallback_large_state_tile():
    # K * V = 128 * 128 > 4096 -> stock path.
    T, K_, V_ = 1024, 128, 128
    q = torch.randn(1, T, H, K_, dtype=DTYPE, device=DEVICE)
    k = torch.randn(1, T, H, K_, dtype=DTYPE, device=DEVICE)
    v = torch.randn(1, T, H, V_, dtype=DTYPE, device=DEVICE)
    NT = T // BT
    h = torch.randn(1, NT, H, K_, V_, dtype=DTYPE, device=DEVICE)
    glog = -torch.rand(1, T, H, dtype=torch.float32, device=DEVICE)
    fast = chunk_fwd_o(q, k, v, h, glog, scale=K_**-0.5)
    assert torch.equal(fast, _stock(q, k, v, h, glog, scale=K_**-0.5))


def test_gate_fallback_gqa():
    # Hg = 64, H = 128 (GQA): the parallel kernel addresses q/k by the
    # value-head count H (no GQA mapping), so the gate must keep GQA on the
    # stock kernel, which maps q/k heads via Hg; output must stay bit-exact.
    T, Hg_, H_, K_, V_ = 1024, 64, 128, 32, 32
    q = torch.randn(1, T, Hg_, K_, dtype=DTYPE, device=DEVICE)
    k = torch.randn(1, T, Hg_, K_, dtype=DTYPE, device=DEVICE)
    v = torch.randn(1, T, H_, V_, dtype=DTYPE, device=DEVICE)
    NT = T // BT
    h = torch.randn(1, NT, H_, K_, V_, dtype=DTYPE, device=DEVICE)
    glog = -torch.rand(1, T, H_, dtype=torch.float32, device=DEVICE)
    fast = chunk_fwd_o(q, k, v, h, glog, scale=SCALE)
    assert torch.equal(fast, _stock(q, k, v, h, glog))


def test_torch_reference_sanity():
    # Loose sanity vs a direct torch implementation of the per-chunk formula
    # (bf16 inputs, fp32 accumulation in both).
    T, H_, K_, V_ = 1024, 32, 32, 32
    g = torch.Generator(device="cpu").manual_seed(2)
    q = torch.randn(1, T, H_, K_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    k = torch.randn(1, T, H_, K_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    v = torch.randn(1, T, H_, V_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    NT = T // BT
    h = torch.randn(1, NT, H_, K_, V_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    glog = -torch.rand(1, T, H_, generator=g, dtype=torch.float32).to(dtype=torch.float32, device=DEVICE)
    out = chunk_fwd_o(q, k, v, h, glog, scale=SCALE)

    neg_inf = torch.tensor(float("-inf"), device=DEVICE)
    idx = torch.arange(BT, device=DEVICE)
    causal = idx[None, :, None] >= idx[None, None, :]  # [t, s]: t >= s
    ref = torch.empty(1, T, H_, V_, device=DEVICE, dtype=torch.float32)
    for n in range(1):
        for c in range(NT):
            sl = slice(c * BT, (c + 1) * BT)
            qc, kc, vc = q.float()[n, sl], k.float()[n, sl], v.float()[n, sl]
            hc = h.float()[n, c]  # [H_, K_, V_]
            gl = glog.float()[n, sl]  # [BT, H_]
            gth = gl.t()  # [H_, BT]
            qh = torch.einsum("thk,hkv->thv", qc, hc)  # [BT, H_, V_]
            qk = torch.einsum("ahk,bhk->ahb", qc, kc)  # [BT, H_, BT]
            diff = gth[:, :, None] - gth[:, None, :]  # [H_, t, s]
            qk = qk.permute(1, 0, 2) * torch.exp(torch.where(diff <= 0, diff, neg_inf))
            qk = torch.where(causal, qk, 0.0)  # t >= s
            intra = torch.einsum("hts,shv->thv", qk, vc)  # [BT, H_, V_]
            oc = (qh * torch.exp(gl)[:, :, None] + intra) * SCALE
            ref[n, sl] = oc
    # out is bf16 (kernel store dtype); compare in fp32 (NPU isclose needs
    # matching dtypes).
    assert torch.allclose(out.float(), ref, atol=2e-1, rtol=5e-2)
