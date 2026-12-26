# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Tests for the chunk-parallel short-sequence fast path in
# chunk_scaled_dot_kkt_fwd (grid (T // BT, H // G) instead of the stock
# persistent (num_core,) loop).
#
# Gate contract (see the wrapper): B == 1, T % 64 == 0, T <= 2048,
# single sequence, Hg == H, H % G == 0 with G = 16 at T <= 1024 else 8,
# K <= 128, T-major contiguous k / beta / g_cumsum. The fast path must be
# bit-exact with the stock kernel; every out-of-gate shape must fall back
# to the stock kernel and keep working.

import pytest
import torch

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.triton.fla.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
from vllm_ascend.ops.triton.fla.utils import prepare_chunk_indices
from vllm_ascend.ops.triton.triton_utils import get_aicore_num

DEVICE = "npu"
pytestmark = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="requires an NPU (triton-ascend backend)",
)


@pytest.fixture(autouse=True)
def _init_device_properties():
    # get_aicore_num requires device properties to be initialized (a full
    # vLLM process does this at startup; standalone pytest does not).
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    init_device_properties_triton()


BT = 64
H = 128
K = 32
DTYPE = torch.bfloat16


def _make(T, Hg=H, K_=K, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = torch.randn(1, T, Hg, K_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    beta = torch.rand(1, T, H, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    # Non-increasing per-chunk cumsum (log-decay style), as produced by
    # chunk_local_cumsum in the GDN pipeline.
    gcum = -torch.rand(1, T, H, generator=g, dtype=torch.float32).to(dtype=torch.float32, device=DEVICE)
    return k, beta, gcum


def _stock(k, beta, gcum, cu_seqlens=None):
    """Run the stock persistent kernel directly (bypasses the fast-path gate)."""
    B, T, Hg, K_ = k.shape
    H_ = beta.shape[-1]
    A = torch.empty(B, T, H_, BT, device=k.device, dtype=torch.float32)
    num_core = get_aicore_num()
    bh_step = B * H_
    if cu_seqlens is None:
        chunk_indices = None
        task_num = (T // BT) * bh_step
    else:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        task_num = len(chunk_indices) * bh_step
    return DeviceOperator.chunk_scaled_dot_kkt_fwd(
        num_core=num_core,
        bh_step=bh_step,
        task_num=task_num,
        k=k,
        beta=torch.permute(beta, (2, 0, 1)).contiguous(),
        g_cumsum=torch.permute(gcum, (2, 0, 1)).contiguous(),
        A=A,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        B=B,
        H=H_,
        Hg=Hg,
        K=K_,
        BT=BT,
        BK=128,
    )


@pytest.mark.parametrize("T", [1024, 2048])
def test_fast_path_bit_exact_vs_stock(T):
    k, beta, gcum = _make(T)
    fast = chunk_scaled_dot_kkt_fwd(k, beta, gcum, output_dtype=torch.float32)
    stock = _stock(k, beta, gcum)
    assert fast.shape == stock.shape == (1, T, H, BT)
    assert torch.equal(fast, stock), "fast path must be bit-exact with the stock kernel"


def test_gate_fallback_long_sequence_uses_stock():
    # T = 3072 > 2048: gate off, wrapper must still work via the stock path.
    T = 3072
    k, beta, gcum = _make(T)
    out = chunk_scaled_dot_kkt_fwd(k, beta, gcum, output_dtype=torch.float32)
    assert torch.equal(out, _stock(k, beta, gcum))


def test_gate_fallback_multi_sequence():
    T = 1024
    k, beta, gcum = _make(T)
    cu = torch.tensor([0, T // 2, T], dtype=torch.int64, device=DEVICE)
    out = chunk_scaled_dot_kkt_fwd(k, beta, gcum, cu_seqlens=cu, output_dtype=torch.float32)
    assert torch.equal(out, _stock(k, beta, gcum, cu_seqlens=cu))


def test_gate_fallback_gqa_head_counts():
    # Hg = 64 != H = 128: gate off (the par kernel indexes k per v-head),
    # stock path handles the GQA mapping.
    T = 1024
    k, beta, gcum = _make(T, Hg=64)
    out = chunk_scaled_dot_kkt_fwd(k, beta, gcum, output_dtype=torch.float32)
    assert torch.equal(out, _stock(k, beta, gcum))


def test_gate_fallback_non_contiguous_beta_g_cumsum():
    # Same shape the gate expects, but non-contiguous (row stride 2H). The
    # par kernel reads beta / g_cumsum with stride H along T, so the gate
    # must fall back to the stock path (which permutes + makes them
    # contiguous). Output must stay bit-exact with the stock kernel.
    T = 1024
    k, beta, gcum = _make(T)
    beta_nc = beta.transpose(1, 2).contiguous().transpose(1, 2)
    gcum_nc = gcum.transpose(1, 2).contiguous().transpose(1, 2)
    assert beta_nc.shape == (1, T, H) and not beta_nc.is_contiguous()
    assert gcum_nc.shape == (1, T, H) and not gcum_nc.is_contiguous()
    out = chunk_scaled_dot_kkt_fwd(k, beta_nc, gcum_nc, output_dtype=torch.float32)
    assert torch.equal(out, _stock(k, beta_nc, gcum_nc))


def test_torch_reference_sanity():
    # Loose sanity vs a direct torch implementation of the per-chunk formula.
    T, H_, K_ = 1024, 32, 32
    g = torch.Generator(device="cpu").manual_seed(1)
    k = torch.randn(1, T, H_, K_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    beta = torch.rand(1, T, H_, generator=g, dtype=torch.float32).to(dtype=DTYPE, device=DEVICE)
    gcum = -torch.rand(1, T, H_, generator=g, dtype=torch.float32).to(dtype=torch.float32, device=DEVICE)
    out = chunk_scaled_dot_kkt_fwd(k, beta, gcum, output_dtype=torch.float32)

    neg_inf = torch.tensor(float("-inf"), device=DEVICE)
    idx = torch.arange(BT, device=DEVICE)
    kf = k.float()
    ref = torch.empty(1, T, H_, BT, device=DEVICE, dtype=torch.float32)
    for n in range(1):
        for c in range(T // BT):
            sl = slice(c * BT, (c + 1) * BT)
            kc = kf[n, sl]  # [BT, H_, K_]
            for h in range(H_):
                hk = kc[:, h, :]
                ak = hk @ hk.transpose(0, 1)
                gh = gcum.float()[n, sl, h]
                diff = gh[:, None] - gh[None, :]
                ak = ak * torch.exp(torch.where(diff <= 0, diff, neg_inf))
                ak = ak * beta.float()[n, sl, h][:, None]
                ak = torch.where(idx[:, None] > idx[None, :], ak, torch.zeros((), device=DEVICE))
                ref[n, sl, h] = ak
    assert torch.allclose(out, ref, atol=2e-2, rtol=2e-2)
