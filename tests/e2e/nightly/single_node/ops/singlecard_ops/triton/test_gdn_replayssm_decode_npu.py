# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card Ascend NPU parity and ACLGraph tests for GDN ReplaySSM standard decode."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("torch_npu")

from vllm_ascend.ops.triton.gdn.gdn_replayssm_decode import gdn_replayssm_decode  # noqa: E402
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton  # noqa: E402


def _gdn_ref_step_fp64(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    H: int,
    HV: int,
    K: int,
    V: int,
    scale: float,
    use_l2norm: bool = True,
) -> torch.Tensor:
    B = mixed_qkv.shape[0]
    ratio = HV // H
    q = mixed_qkv[:, : H * K].view(B, H, K).to(torch.float64)
    k = mixed_qkv[:, H * K : 2 * H * K].view(B, H, K).to(torch.float64)
    v = mixed_qkv[:, 2 * H * K :].view(B, HV, V).to(torch.float64)
    if use_l2norm:
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * scale
    g = -torch.exp(A_log.to(torch.float64)) * F.softplus(a.to(torch.float64) + dt_bias.to(torch.float64))
    alpha = torch.exp(g)
    beta = torch.sigmoid(b.to(torch.float64))

    out = torch.zeros((B, HV, V), dtype=torch.float64)
    for n in range(B):
        slot = int(state_indices[n].item())
        if slot <= 0:
            continue
        for hv in range(HV):
            h = hv // ratio
            s = state[slot, hv] * alpha[n, hv]
            d = beta[n, hv] * (v[n, hv] - s @ k[n, h])
            s = s + torch.outer(d, k[n, h])
            state[slot, hv] = s
            out[n, hv] = s @ q[n, h]
    return out


@pytest.mark.parametrize(
    "B,H,HV,K,V,L,state_dtype,use_cube_bmm,use_compact_buf",
    [
        (8, 4, 8, 128, 128, 16, torch.float32, True, False),
        (8, 4, 8, 128, 128, 16, torch.bfloat16, True, True),
        (6, 4, 8, 128, 128, 16, torch.float32, False, True),
        (4, 4, 12, 128, 128, 8, torch.float32, True, False),  # non-power-of-two HV
    ],
)
def test_gdn_replayssm_decode_multi_window_parity(
    B, H, HV, K, V, L, state_dtype, use_cube_bmm, use_compact_buf
):
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    torch.manual_seed(42)

    slots = B + 6
    # Use padded outer stride to simulate hybrid KV-pool page padding.
    backing = torch.zeros((slots, HV * V * K + 256), device=device, dtype=state_dtype)
    state = backing[:, : HV * V * K].view(slots, HV, V, K)
    state[1 : B + 1].normal_(0, 0.05)
    ref_state = state.cpu().to(torch.float64).clone()

    buf_slots = (B + 2) if use_compact_buf else slots
    d_cache = torch.zeros((buf_slots, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((buf_slots, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((buf_slots, HV, L), device=device, dtype=torch.float32)

    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.3 - 1.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.2
    # Include a null slot (0) in the last row to test null-page isolation.
    ssm_indices = torch.arange(2, B + 2, device=device, dtype=torch.int32)
    ssm_indices[-1] = 0
    buf_indices = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    buf_indices[-1] = 0
    null_before = backing[0].clone()

    scale = K**-0.5
    steps = 2 * L + 3
    for step in range(steps):
        mixed_qkv = torch.randn(B, 2 * H * K + HV * V, device=device, dtype=torch.bfloat16) * 0.2
        a = torch.randn(B, HV, device=device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(B, HV, device=device, dtype=torch.bfloat16) * 0.2
        wp = torch.full((B,), step % L, device=device, dtype=torch.int32)
        ifl = torch.full((B,), 1 if (step % L) == (L - 1) else 0, device=device, dtype=torch.int8)
        out = torch.empty((B, HV, V), device=device, dtype=torch.bfloat16)

        gdn_replayssm_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            out=out,
            ssm_state_indices=ssm_indices,
            buf_state_indices=buf_indices if use_compact_buf else None,
            write_pos=wp,
            is_flush=ifl,
            scale=scale,
            use_qk_l2norm_in_kernel=True,
            use_cube_bmm_flush=use_cube_bmm,
        )
        ref_out = _gdn_ref_step_fp64(
            mixed_qkv.cpu(), a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu(),
            ref_state, ssm_indices.cpu(), H, HV, K, V, scale, True,
        )
        assert (out[-1] == 0).all()
        tol = 3e-2 if state_dtype == torch.bfloat16 else 1.5e-2
        torch.testing.assert_close(out.cpu().to(torch.float64), ref_out, atol=tol, rtol=tol)
        # Checkpoint must remain untouched on non-flush steps.
        if (step % L) == (L - 1):
            st_tol = 5e-2 if state_dtype == torch.bfloat16 else 2e-2
            for n in range(B - 1):
                slot = int(ssm_indices[n].item())
                torch.testing.assert_close(
                    state[slot].cpu().to(torch.float64), ref_state[slot], atol=st_tol, rtol=st_tol
                )

    torch.testing.assert_close(backing[0], null_before, atol=0, rtol=0)
    # Tail padding bytes in backing storage must be completely untouched.
    assert (backing[:, HV * V * K :] == 0).all()


def test_gdn_replayssm_decode_aclgraph_zero_sync():
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()

    B, H, HV, K, V, L = 8, 4, 8, 128, 128, 16
    state = torch.randn((B + 2, HV, V, K), device=device, dtype=torch.float32) * 0.05
    d_cache = torch.zeros((B + 2, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((B + 2, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((B + 2, HV, L), device=device, dtype=torch.float32)
    mixed_qkv = torch.randn((B, 2 * H * K + HV * V), device=device, dtype=torch.bfloat16) * 0.2
    a = torch.randn((B, HV), device=device, dtype=torch.bfloat16) * 0.1
    b = torch.randn((B, HV), device=device, dtype=torch.bfloat16) * 0.1
    A_log = torch.randn((HV,), device=device, dtype=torch.float32) * 0.2 - 1.5
    dt_bias = torch.randn((HV,), device=device, dtype=torch.float32) * 0.1
    idx = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    wp = torch.zeros((B,), device=device, dtype=torch.int32)
    ifl = torch.zeros((B,), device=device, dtype=torch.int8)
    out = torch.empty((B, HV, V), device=device, dtype=torch.bfloat16)

    # Warmup outside graph capture
    for _ in range(2):
        gdn_replayssm_decode(
            mixed_qkv, a, b, A_log, dt_bias, state, d_cache, k_cache, g_cache,
            out, idx, wp, ifl, has_flush=True, has_non_flush=True, use_cube_bmm_flush=False,
        )
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        gdn_replayssm_decode(
            mixed_qkv, a, b, A_log, dt_bias, state, d_cache, k_cache, g_cache,
            out, idx, wp, ifl, has_flush=True, has_non_flush=True, use_cube_bmm_flush=False,
        )
    for step in range(L):
        wp.fill_(step)
        ifl.fill_(1 if step == L - 1 else 0)
        g.replay()
    torch.npu.synchronize()
    assert torch.isfinite(out).all()


def test_gdn_replayssm_decode_flush_only_and_all_null_isolation():
    """Verify Pure-AIV flush-only path and all-null batch cleanly zero null outputs."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    torch.manual_seed(7)

    B, H, HV, K, V, L = 4, 4, 8, 128, 128, 8
    state = torch.zeros((B + 2, HV, V, K), device=device, dtype=torch.float32)
    state[1:B].normal_(0, 0.05)
    ref_state = state.cpu().to(torch.float64).clone()
    d_cache = torch.zeros((B + 2, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((B + 2, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((B + 2, HV, L), device=device, dtype=torch.float32)
    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.2 - 1.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.1
    mixed_qkv = torch.randn(B, 2 * H * K + HV * V, device=device, dtype=torch.bfloat16) * 0.2
    a = torch.randn(B, HV, device=device, dtype=torch.bfloat16) * 0.2
    b = torch.randn(B, HV, device=device, dtype=torch.bfloat16) * 0.2
    idx = torch.tensor([1, 2, 3, 0], device=device, dtype=torch.int32)
    wp = torch.zeros((B,), device=device, dtype=torch.int32)
    ifl = torch.tensor([1, 1, 1, 0], device=device, dtype=torch.int8)
    out = torch.full((B, HV, V), float("nan"), device=device, dtype=torch.bfloat16)

    gdn_replayssm_decode(
        mixed_qkv, a, b, A_log, dt_bias, state, d_cache, k_cache, g_cache,
        out, idx, wp, ifl, has_flush=True, has_non_flush=False, use_cube_bmm_flush=False,
    )
    ref_out = _gdn_ref_step_fp64(
        mixed_qkv.cpu(), a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu(),
        ref_state, idx.cpu(), H, HV, K, V, K**-0.5, True,
    )
    assert (out[-1] == 0).all()
    torch.testing.assert_close(out.cpu().to(torch.float64), ref_out, atol=1.5e-2, rtol=1.5e-2)

    # All-null batch via explicit hints must zero output without launching kernels.
    out_null = torch.full((B, HV, V), float("nan"), device=device, dtype=torch.bfloat16)
    gdn_replayssm_decode(
        mixed_qkv, a, b, A_log, dt_bias, state, d_cache, k_cache, g_cache,
        out_null, torch.zeros_like(idx), wp, torch.zeros_like(ifl),
        has_flush=False, has_non_flush=False,
    )
    assert (out_null == 0).all()


@pytest.mark.parametrize(
    "H,HV,L,state_dtype,use_cube_bmm",
    [
        (4, 8, 16, torch.float32, True),
        (4, 8, 16, torch.bfloat16, False),
        (4, 12, 8, torch.float32, True),
    ],
)
def test_gdn_replayssm_decode_staggered_mixed_batch_parity(H, HV, L, state_dtype, use_cube_bmm):
    """Verify mixed NF+FL rows in the same batch (staggered continuous batching)."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    init_device_properties_triton()
    torch.manual_seed(123)

    B, K, V = 8, 128, 128
    slots = B + 4
    state = torch.randn((slots, HV, V, K), device=device, dtype=state_dtype) * 0.05
    state[0].zero_()
    ref_state = state.cpu().to(torch.float64).clone()
    d_cache = torch.zeros((slots, HV, L, V), device=device, dtype=torch.bfloat16)
    k_cache = torch.zeros((slots, H, L, K), device=device, dtype=torch.bfloat16)
    g_cache = torch.zeros((slots, HV, L), device=device, dtype=torch.float32)
    A_log = torch.randn(HV, device=device, dtype=torch.float32) * 0.3 - 1.5
    dt_bias = torch.randn(HV, device=device, dtype=torch.float32) * 0.2
    idx = torch.arange(1, B + 1, device=device, dtype=torch.int32)
    idx[-1] = 0

    phases = [0, 3, 7, L - 2, L - 1, 1, L // 2, 0]
    cur_wp = [0] * B
    scale = K**-0.5
    for step in range(L + 4):
        mixed_qkv = torch.randn(B, 2 * H * K + HV * V, device=device, dtype=torch.bfloat16) * 0.2
        a = torch.randn(B, HV, device=device, dtype=torch.bfloat16) * 0.2
        b = torch.randn(B, HV, device=device, dtype=torch.bfloat16) * 0.2
        fl_list = [1 if ((step + phases[n]) % L == L - 1 and n < B - 1) else 0 for n in range(B)]
        wp = torch.tensor(cur_wp, device=device, dtype=torch.int32)
        ifl = torch.tensor(fl_list, device=device, dtype=torch.int8)
        out = torch.full((B, HV, V), float("nan"), device=device, dtype=torch.bfloat16)

        gdn_replayssm_decode(
            mixed_qkv, a, b, A_log, dt_bias, state, d_cache, k_cache, g_cache,
            out, idx, wp, ifl, scale=scale,
            has_flush=True, has_non_flush=True, use_cube_bmm_flush=use_cube_bmm,
        )
        ref_out = _gdn_ref_step_fp64(
            mixed_qkv.cpu(), a.cpu(), b.cpu(), A_log.cpu(), dt_bias.cpu(),
            ref_state, idx.cpu(), H, HV, K, V, scale, True,
        )
        assert (out[-1] == 0).all()
        tol = 3e-2 if state_dtype == torch.bfloat16 else 1.5e-2
        torch.testing.assert_close(out.cpu().to(torch.float64), ref_out, atol=tol, rtol=tol)
        for n in range(B - 1):
            cur_wp[n] = 0 if fl_list[n] else (cur_wp[n] + 1)
    assert (state[0] == 0).all()
