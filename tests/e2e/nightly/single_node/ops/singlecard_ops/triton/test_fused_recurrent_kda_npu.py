# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
"""Precision tests for vllm's fused_recurrent_kda Triton operator on NPU.

Tests the recurrent-mode (decode) kernel against a naive PyTorch recurrent
reference implementation. Both ref and kernel use the same token-by-token
recurrence algorithm, so errors are purely from FP accumulation differences
on NPU triton-ascend.
"""

import pytest
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.kda.gate import apply_kda_gate
from vllm_ascend.ops.triton.kda.kda import fused_recurrent_kda

DEVICE = "npu"

# Both ref and kernel use the same recurrent algorithm; errors come from
# FP accumulation differences on NPU triton-ascend.
NPU_RMSE_RATIO_O = 0.005
NPU_RMSE_RATIO_HT = 0.005


def reference_l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    x = x.to(torch.float32)
    return (x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + eps)).to(dtype)


def naive_recurrent_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Naive recurrent KDA reference (pure PyTorch, runs on any device).

    Ported from flash-linear-attention/fla/ops/kda/naive.py.
    """
    dtype = v.dtype
    B, T, H, K, V = *q.shape, v.shape[-1]
    if scale is None:
        scale = K**-0.5

    q, k, v, g, beta = map(lambda x: x.to(torch.float), [q, k, v, g, beta])
    q = q * scale

    S = k.new_zeros(B, H, K, V).to(q)
    if initial_state is not None:
        S += initial_state
    o = torch.zeros_like(v)
    for i in range(T):
        q_i, k_i, v_i, g_i, b_i = q[:, i], k[:, i], v[:, i], g[:, i], beta[:, i]
        S = S * g_i[..., None].exp()
        S = S + torch.einsum(
            "bhk,bhv->bhkv",
            b_i[..., None] * k_i,
            v_i - (k_i[..., None] * S).sum(-2),
        )
        o[:, i] = torch.einsum("bhk,bhkv->bhv", q_i, S)
    if not output_final_state:
        S = None
    return o.to(dtype), S


def assert_close(
    name: str,
    ref: torch.Tensor,
    tri: torch.Tensor,
    ratio: float,
    err_atol: float = 1e-6,
):
    """RMSE-based relative error comparison (same logic as FLA's assert_close)."""
    abs_err = (ref.detach() - tri.detach()).flatten().abs().max().item()
    rmse_diff = (ref.detach() - tri.detach()).flatten().square().mean().sqrt().item()
    rmse_base = ref.detach().flatten().square().mean().sqrt().item()
    rel_err = rmse_diff / (rmse_base + 1e-8)
    print(f"{name:>8} | max abs err: {abs_err:.6f} | rmse ratio: {rel_err:.6f} | threshold: {ratio}")
    if abs_err <= err_atol:
        return
    assert not torch.isnan(ref).any(), f"{name}: NaN detected in ref"
    assert not torch.isnan(tri).any(), f"{name}: NaN detected in tri"
    assert rel_err < ratio, f"{name}: max abs err {abs_err:.6f}, rmse ratio {rel_err:.6f} >= {ratio}"


# ---------------------------------------------------------------------------
# Test 1: Non-inplace varlen (clean output / state comparison)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens", "dtype"),
    [
        pytest.param(
            *test,
            id="H{}-D{}-cu{}-{}".format(*test),
        )
        for test in [
            # Decode: single token per sequence
            (32, 128, [0, 1], torch.float16),
            (32, 128, [0, 1, 2, 3, 4], torch.float16),
            (32, 128, [0, 1, 2, 3, 4, 5, 6, 7, 8], torch.float16),
            # Short sequences (multi-token recurrent)
            (32, 128, [0, 16], torch.float16),
            (32, 128, [0, 8, 24], torch.float16),
            (32, 128, [0, 4, 8, 16], torch.float16),
            (32, 128, [0, 64], torch.float16),
            # Different head count
            (64, 128, [0, 1, 2, 3, 4], torch.float16),
            # BFloat16
            (32, 128, [0, 1, 2, 3, 4], torch.bfloat16),
            (32, 128, [0, 8, 24], torch.bfloat16),
        ]
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_fused_recurrent_kda(
    H: int,
    D: int,
    cu_seqlens: list[int],
    dtype: torch.dtype,
):
    """Non-inplace varlen mode — easiest to verify output and per-token state."""
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    B = 1

    torch.manual_seed(42)
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(DEVICE)

    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(dtype)
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()
    # Kernel layout: [T, H, V, K] = [T, H, D, D].
    # For varlen without ssm_state_indices, seq i reads from h0[cu_seqlens[i]].
    h0 = torch.randn(T, H, D, D, dtype=torch.float32, device=DEVICE)

    # --- naive reference per sequence ---
    ref_outputs = []
    ref_states = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        q_i = reference_l2norm(q[:, s:e].contiguous())
        k_i = reference_l2norm(k[:, s:e].contiguous())
        # Kernel state [H, V, K] -> naive [H, K, V]
        init_state_i = h0[s].transpose(-1, -2).unsqueeze(0)
        o_i, ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, s:e],
            g[:, s:e],
            beta[:, s:e],
            initial_state=init_state_i,
            output_final_state=True,
        )
        ref_outputs.append(o_i)
        ref_states.append(ht_i)
    ref_o = torch.cat(ref_outputs, dim=1)

    # --- Triton kernel ---
    tri_o, tri_ht = fused_recurrent_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        inplace_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
    )

    assert not torch.isnan(tri_o).any(), "Triton output o contains NaN"
    assert not torch.isnan(tri_ht).any(), "Triton output ht contains NaN"

    assert_close("o", ref_o, tri_o, NPU_RMSE_RATIO_O)
    # Compare final state per sequence: tri_ht[eos-1] in kernel layout [H,V,K]
    for i in range(N):
        e = cu_seqlens[i + 1]
        tri_state = tri_ht[e - 1].transpose(-1, -2).unsqueeze(0)
        assert_close(f"ht_{i}", ref_states[i], tri_state, NPU_RMSE_RATIO_HT)


# ---------------------------------------------------------------------------
# Test 2: Inplace decode with ssm_state_indices (vllm actual pattern)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("H", "D", "N", "dtype"),
    [
        pytest.param(
            *test,
            id="H{}-D{}-N{}-{}".format(*test),
        )
        for test in [
            (32, 128, 1, torch.float16),
            (32, 128, 4, torch.float16),
            (32, 128, 16, torch.float16),
            (64, 128, 4, torch.float16),
            (32, 128, 4, torch.bfloat16),
        ]
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_fused_recurrent_kda_decode_inplace(
    H: int,
    D: int,
    N: int,
    dtype: torch.dtype,
):
    """Decode with inplace state update + ssm_state_indices — vllm usage."""
    B = 1
    T = N  # one token per sequence
    cu_seqlens = list(range(N + 1))  # [0, 1, 2, ..., N]

    torch.manual_seed(42)
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(DEVICE)

    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)).to(dtype)
    beta = torch.rand(B, T, H, dtype=dtype, device=DEVICE).sigmoid()

    # State buffer: slot 0 is NULL (invalid), slots 1..N are valid
    max_slots = N + 1
    state_buf = torch.randn(max_slots, H, D, D, dtype=torch.float32, device=DEVICE)
    state_buf[0] = 0  # NULL slot

    # ssm_state_indices: seq i -> slot (i + 1), all valid (> 0)
    ssm_state_indices = torch.arange(1, N + 1, dtype=torch.long, device=DEVICE)

    # --- naive reference per sequence ---
    ref_outputs = []
    ref_states = []
    for i in range(N):
        slot = i + 1
        q_i = reference_l2norm(q[:, i : i + 1].contiguous())
        k_i = reference_l2norm(k[:, i : i + 1].contiguous())
        init_state_i = state_buf[slot].transpose(-1, -2).unsqueeze(0)
        o_i, ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, i : i + 1],
            g[:, i : i + 1],
            beta[:, i : i + 1],
            initial_state=init_state_i,
            output_final_state=True,
        )
        ref_outputs.append(o_i)
        ref_states.append(ht_i)
    ref_o = torch.cat(ref_outputs, dim=1)

    # --- Triton kernel — inplace updates state_buf ---
    state_buf_tri = state_buf.clone()
    tri_o, _ = fused_recurrent_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=state_buf_tri,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
        ssm_state_indices=ssm_state_indices,
    )

    assert not torch.isnan(tri_o).any(), "Triton output o contains NaN"
    assert_close("o", ref_o, tri_o, NPU_RMSE_RATIO_O)

    # Verify inplace state update at each slot
    for i in range(N):
        slot = i + 1
        tri_state = state_buf_tri[slot].transpose(-1, -2).unsqueeze(0)
        assert_close(f"ht_{i}", ref_states[i], tri_state, NPU_RMSE_RATIO_HT)

    # Verify NULL slot was not modified
    assert torch.all(state_buf_tri[0] == 0), "NULL slot (0) should not be modified"


# ---------------------------------------------------------------------------
# Test 3: Float32 — isolate algorithmic error from dtype precision
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("H", "D", "cu_seqlens"),
    [
        pytest.param(
            *test,
            id="H{}-D{}-cu{}".format(*test),
        )
        for test in [
            (32, 128, [0, 1]),
            (32, 128, [0, 1, 2, 3, 4]),
            (32, 128, [0, 16]),
            (32, 128, [0, 8, 24]),
        ]
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_fused_recurrent_kda_fp32(
    H: int,
    D: int,
    cu_seqlens: list[int],
):
    """Float32 test to isolate algorithmic error from dtype precision."""
    T = cu_seqlens[-1]
    N = len(cu_seqlens) - 1
    B = 1

    torch.manual_seed(42)
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(DEVICE)

    q = torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE)
    g = F.logsigmoid(torch.randn(B, T, H, D, dtype=torch.float32, device=DEVICE))
    beta = torch.rand(B, T, H, dtype=torch.float32, device=DEVICE).sigmoid()
    h0 = torch.randn(T, H, D, D, dtype=torch.float32, device=DEVICE)

    ref_outputs = []
    ref_states = []
    for i in range(N):
        s, e = cu_seqlens[i], cu_seqlens[i + 1]
        q_i = reference_l2norm(q[:, s:e].contiguous())
        k_i = reference_l2norm(k[:, s:e].contiguous())
        init_state_i = h0[s].transpose(-1, -2).unsqueeze(0)
        o_i, ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, s:e],
            g[:, s:e],
            beta[:, s:e],
            initial_state=init_state_i,
            output_final_state=True,
        )
        ref_outputs.append(o_i)
        ref_states.append(ht_i)
    ref_o = torch.cat(ref_outputs, dim=1)

    tri_o, tri_ht = fused_recurrent_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=g.clone(),
        beta=beta.clone(),
        initial_state=h0.clone(),
        inplace_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
    )

    assert not torch.isnan(tri_o).any(), "Triton output o contains NaN"
    assert not torch.isnan(tri_ht).any(), "Triton output ht contains NaN"

    assert_close("o", ref_o, tri_o, NPU_RMSE_RATIO_O)
    for i in range(N):
        e = cu_seqlens[i + 1]
        tri_state = tri_ht[e - 1].transpose(-1, -2).unsqueeze(0)
        assert_close(f"ht_{i}", ref_states[i], tri_state, NPU_RMSE_RATIO_HT)


# ---------------------------------------------------------------------------
# Test 4: Fused bounded gate + sigmoid_beta + direct out writeback + NPUGraph
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.parametrize(
    ("H", "D", "N", "dtype", "state_dtype", "use_bias", "lower_bound"),
    [
        (32, 128, 1, torch.bfloat16, torch.float32, True, -5.0),
        (32, 128, 4, torch.bfloat16, torch.float32, True, -4.0),
        (32, 128, 4, torch.bfloat16, torch.bfloat16, True, None),
        (32, 128, 4, torch.float16, torch.float32, False, -5.0),
        (64, 128, 4, torch.float16, torch.float32, True, -5.0),
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_fused_recurrent_kda_fused_gate_and_direct_out(
    H: int,
    D: int,
    N: int,
    dtype: torch.dtype,
    state_dtype: torch.dtype,
    use_bias: bool,
    lower_bound: float | None,
):
    """Verify fused compute_gate + sigmoid_beta + direct out writeback against reference."""
    B = 1
    T = N
    cu_seqlens = list(range(N + 1))

    torch.manual_seed(42)
    cu_seqlens_t = torch.LongTensor(cu_seqlens).to(DEVICE)

    q = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    raw_g = torch.randn(B, T, H, D, dtype=dtype, device=DEVICE)
    raw_g[0, 0, 0, 0] = -100.0
    raw_g[0, 0, 0, 1] = 100.0
    raw_beta = torch.randn(B, T, H, dtype=dtype, device=DEVICE)
    a_log = torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5
    g_bias = torch.randn(H * D, dtype=torch.float32, device=DEVICE) * 0.2 if use_bias else None

    state_buf = torch.randn(N + 1, H, D, D, dtype=state_dtype, device=DEVICE)
    state_buf[0] = 0
    ssm_state_indices = torch.arange(1, N + 1, dtype=torch.long, device=DEVICE)

    resolved_lb = -5.0 if lower_bound is None else lower_bound
    g_ref = apply_kda_gate(raw_g, a_log, g_bias, safe_gate=True, lower_bound=resolved_lb)
    beta_ref = raw_beta.float().sigmoid()

    ref_outputs = []
    ref_states = []
    for i in range(N):
        slot = i + 1
        q_i = reference_l2norm(q[:, i : i + 1].contiguous())
        k_i = reference_l2norm(k[:, i : i + 1].contiguous())
        init_state_i = state_buf[slot].float().transpose(-1, -2).unsqueeze(0)
        o_i, ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, i : i + 1],
            g_ref[:, i : i + 1],
            beta_ref[:, i : i + 1],
            initial_state=init_state_i,
            output_final_state=True,
        )
        ref_outputs.append(o_i)
        ref_states.append(ht_i)
    ref_o = torch.cat(ref_outputs, dim=1)

    state_buf_tri = state_buf.clone()
    out_buf = torch.full_like(v, float("nan"))
    tri_o, _ = fused_recurrent_kda(
        q=q.clone(),
        k=k.clone(),
        v=v.clone(),
        g=raw_g.clone(),
        beta=raw_beta.clone(),
        initial_state=state_buf_tri,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
        ssm_state_indices=ssm_state_indices,
        out=out_buf,
        sigmoid_beta=True,
        a_log=a_log,
        g_bias=g_bias,
        compute_gate=True,
        lower_bound=lower_bound,
    )

    assert tri_o is out_buf
    assert not torch.isnan(tri_o).any(), "Triton output o contains NaN"
    assert not torch.isnan(state_buf_tri).any(), "Triton state contains NaN"
    assert_close("o", ref_o, tri_o, NPU_RMSE_RATIO_O)
    bf16_state_rmse_ratio = 0.01
    ht_ratio = bf16_state_rmse_ratio if state_dtype == torch.bfloat16 else NPU_RMSE_RATIO_HT
    for i in range(N):
        slot = i + 1
        tri_state = state_buf_tri[slot].float().transpose(-1, -2).unsqueeze(0)
        assert_close(f"ht_{i}", ref_states[i], tri_state, ht_ratio)
    assert torch.all(state_buf_tri[0] == 0), "NULL slot (0) should not be modified"


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_fused_recurrent_kda_multitoken_ragged_gqa_and_null_slot():
    """Cover multi-token 1D slots with fused gate, ragged K/V masks, GQA K!=V, headwise beta, and null slot."""
    torch.manual_seed(11)
    # 1. Multi-token ragged K=V=96 (HAS_K_MASK=True, HAS_V_MASK=True) with 1D ssm_state_indices + null slot 0
    H, HV, K, V = 4, 8, 96, 96
    cu = torch.tensor([0, 3, 5, 8], dtype=torch.long, device=DEVICE)
    slots = torch.tensor([1, 0, 2], dtype=torch.long, device=DEVICE)
    T = int(cu[-1].item())
    q = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=DEVICE)
    k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=DEVICE)
    v = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=DEVICE)
    raw_g = torch.randn(1, T, HV, K, dtype=torch.bfloat16, device=DEVICE)
    raw_beta = torch.randn(1, T, HV, V, dtype=torch.bfloat16, device=DEVICE)  # headwise beta
    a_log = torch.randn(HV, dtype=torch.float32, device=DEVICE) * 0.5
    g_bias = torch.randn(HV * K, dtype=torch.float32, device=DEVICE) * 0.2
    state_init = torch.randn(3, HV, V, K, dtype=torch.float32, device=DEVICE)
    state_init[0] = 0

    g_ref = apply_kda_gate(raw_g, a_log, g_bias, safe_gate=True, lower_bound=-5.0)
    beta_ref = raw_beta.float().sigmoid()
    state_tri = state_init.clone()
    out_buf = torch.zeros_like(v)
    tri_o, _ = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=raw_beta,
        initial_state=state_tri,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu,
        ssm_state_indices=slots,
        out=out_buf,
        sigmoid_beta=True,
        a_log=a_log,
        g_bias=g_bias,
        compute_gate=True,
        lower_bound=-5.0,
    )
    assert tri_o is out_buf
    assert torch.all(state_tri[0] == 0), "NULL slot (0) must remain unmodified"
    assert torch.all(tri_o[:, 3:5] == 0), "NULL-slot sequence rows must remain untouched"
    for seq_idx, (bos, eos, slot) in enumerate([(0, 3, 1), (5, 8, 2)]):
        q_i = reference_l2norm(q[:, bos:eos].repeat_interleave(HV // H, dim=2))
        k_i = reference_l2norm(k[:, bos:eos].repeat_interleave(HV // H, dim=2))
        h0_i = state_init[slot].float().transpose(-1, -2).unsqueeze(0)
        ref_o_i, ref_ht_i = naive_recurrent_kda(
            q_i,
            k_i,
            v[:, bos:eos],
            g_ref[:, bos:eos],
            beta_ref[:, bos:eos],
            initial_state=h0_i,
            output_final_state=True,
        )
        assert_close(f"ragged_o_{seq_idx}", ref_o_i, tri_o[:, bos:eos], NPU_RMSE_RATIO_O)
        assert_close(
            f"ragged_ht_{seq_idx}", ref_ht_i, state_tri[slot].float().transpose(-1, -2).unsqueeze(0), NPU_RMSE_RATIO_HT
        )

    # 2. Non-varlen B=2, K=256 (BV=32), initial_state=None -> final_state shape (B*T, HV, V, K)
    B2, T2, H2, K2, V2 = 2, 2, 4, 256, 64
    q2 = torch.randn(B2, T2, H2, K2, dtype=torch.bfloat16, device=DEVICE)
    k2 = torch.randn(B2, T2, H2, K2, dtype=torch.bfloat16, device=DEVICE)
    v2 = torch.randn(B2, T2, H2, V2, dtype=torch.bfloat16, device=DEVICE)
    g2 = -torch.rand(B2, T2, H2, K2, dtype=torch.float32, device=DEVICE) * 0.5
    beta2 = torch.rand(B2, T2, H2, dtype=torch.float32, device=DEVICE) * 0.5
    tri_o2, tri_ht2 = fused_recurrent_kda(
        q=q2, k=k2, v=v2, g=g2, beta=beta2, initial_state=None, inplace_final_state=True, use_qk_l2norm_in_kernel=True
    )
    assert tri_ht2.shape == (B2 * T2, H2, V2, K2)
    ref_o2, ref_ht2 = naive_recurrent_kda(
        reference_l2norm(q2), reference_l2norm(k2), v2, g2, beta2, initial_state=None, output_final_state=True
    )
    assert_close("nonvarlen_k256_o", ref_o2, tri_o2, NPU_RMSE_RATIO_O)
    assert_close(
        "nonvarlen_k256_ht_b0", ref_ht2[0:1], tri_ht2[T2 - 1].float().transpose(-1, -2).unsqueeze(0), NPU_RMSE_RATIO_HT
    )
    assert_close(
        "nonvarlen_k256_ht_b1",
        ref_ht2[1:2],
        tri_ht2[2 * T2 - 1].float().transpose(-1, -2).unsqueeze(0),
        NPU_RMSE_RATIO_HT,
    )


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3), reason="Requires Ascend A2/A3"
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_fused_recurrent_kda_npugraph():
    """Verify fused_recurrent_kda with fused gate captures and replays under NPUGraph."""
    H, D, N = 32, 128, 4
    dtype = torch.bfloat16
    torch.manual_seed(7)

    cu_seqlens_t = torch.LongTensor(list(range(N + 1))).to(DEVICE)
    q = torch.randn(1, N, H, D, dtype=dtype, device=DEVICE)
    k = torch.randn(1, N, H, D, dtype=dtype, device=DEVICE)
    v = torch.randn(1, N, H, D, dtype=dtype, device=DEVICE)
    raw_g = torch.randn(1, N, H, D, dtype=dtype, device=DEVICE)
    raw_beta = torch.randn(1, N, H, dtype=dtype, device=DEVICE)
    a_log = torch.randn(H, dtype=torch.float32, device=DEVICE) * 0.5
    g_bias = torch.randn(H * D, dtype=torch.float32, device=DEVICE) * 0.2
    state_init = torch.randn(N + 1, H, D, D, dtype=torch.float32, device=DEVICE)
    state_init[0] = 0
    ssm_state_indices = torch.arange(1, N + 1, dtype=torch.long, device=DEVICE)

    state_graph = state_init.clone()
    out_graph = torch.empty_like(v)

    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=raw_beta,
            initial_state=state_graph,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens_t,
            ssm_state_indices=ssm_state_indices,
            out=out_graph,
            sigmoid_beta=True,
            a_log=a_log,
            g_bias=g_bias,
            compute_gate=True,
            lower_bound=-5.0,
        )
    stream.synchronize()

    state_graph.copy_(state_init)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.stream(stream), torch.npu.graph(graph, stream=stream):
        fused_recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=raw_g,
            beta=raw_beta,
            initial_state=state_graph,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens_t,
            ssm_state_indices=ssm_state_indices,
            out=out_graph,
            sigmoid_beta=True,
            a_log=a_log,
            g_bias=g_bias,
            compute_gate=True,
            lower_bound=-5.0,
        )
    stream.synchronize()

    # Poison out_graph and mutate all dynamic input tensors before replay so stale
    # warmup values can never produce a false-green pass.
    out_graph.fill_(float("nan"))
    q.normal_()
    k.normal_()
    v.normal_()
    raw_g.normal_()
    raw_beta.normal_()
    state_graph.copy_(state_init)
    torch.npu.synchronize()
    graph.replay()
    torch.npu.synchronize()

    state_eager = state_init.clone()
    out_eager, _ = fused_recurrent_kda(
        q=q,
        k=k,
        v=v,
        g=raw_g,
        beta=raw_beta,
        initial_state=state_eager,
        inplace_final_state=True,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens_t,
        ssm_state_indices=ssm_state_indices,
        sigmoid_beta=True,
        a_log=a_log,
        g_bias=g_bias,
        compute_gate=True,
        lower_bound=-5.0,
    )
    assert not torch.isnan(out_graph).any(), "NPUGraph replay did not write out_graph"
    torch.testing.assert_close(out_graph, out_eager, rtol=0, atol=0)
    torch.testing.assert_close(state_graph, state_eager, rtol=0, atol=0)
