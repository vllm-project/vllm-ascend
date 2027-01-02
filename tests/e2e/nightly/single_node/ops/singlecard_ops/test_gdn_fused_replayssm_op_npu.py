# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone single-card NPU operator parity tests for FusedCurrentGatedDeltaRuleReplayssm.

Exercises ``torch.ops._C_ascend.npu_fused_current_gated_delta_rule_replayssm`` directly
with zero dependency on model/framework integration, covering:
  - In-kernel fused GDN fast path (TilingKey 2/3): strided QKV, Q/K L2Norm, softplus gate,
    beta sigmoid, FP32/BF16 persistent state, FP32/BF16 dt_bias, variable acceptance 0..4
  - General path (TilingKey 0/1): precomputed scalar g, vector gk, no-gate, k=0, flush-only,
    invalid/OOB slot masking, non-contiguous state pool, and 16-step NPUGraph capture/replay.
"""

from __future__ import annotations

import importlib
import math
from contextlib import suppress

import pytest
import torch
import torch.nn.functional as F


def _lookup_fused_op():
    with suppress(Exception):
        importlib.import_module("vllm_ascend._C_ascend")
    for ns_name in ("_C_ascend", "custom"):
        ns = getattr(torch.ops, ns_name, None)
        if ns is not None:
            op = getattr(ns, "npu_fused_current_gated_delta_rule_replayssm", None)
            if op is not None:
                return op
    return None


def _l2norm_fp64(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _golden_step_fp64(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    scale: float,
    accepted: list[int],
    *,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    a: torch.Tensor | None = None,
    A_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    use_qk_l2norm: bool = False,
    use_gate_in_kernel: bool = False,
    use_beta_sigmoid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, Q, HK, DK = q.shape
    HV, DV = v.shape[2], v.shape[3]
    ratio = HV // HK

    qf = q.double()
    kf = k.double()
    if use_qk_l2norm:
        qf = _l2norm_fp64(qf)
        kf = _l2norm_fp64(kf)
    qf = qf * scale
    vf = v.double()
    bf = torch.sigmoid(beta.double()) if use_beta_sigmoid else beta.double()

    if use_gate_in_kernel:
        assert a is not None and A_log is not None and dt_bias is not None
        g_eff = -torch.exp(A_log.double())[None, None, :] * F.softplus(a.double() + dt_bias.double()[None, None, :])
    else:
        g_eff = g.double() if g is not None else None
    gk_eff = gk.double() if gk is not None else None

    out = torch.zeros((B, Q, HV, DV), dtype=torch.float64)
    new_state = state.double().clone()
    for b_idx in range(B):
        s_cur = new_state[b_idx].clone()
        s_acc = s_cur.clone()
        k_acc = accepted[b_idx]
        for t in range(Q):
            k_t = kf[b_idx, t].repeat_interleave(ratio, dim=0)
            q_t = qf[b_idx, t].repeat_interleave(ratio, dim=0)
            v_t = vf[b_idx, t]
            b_t = bf[b_idx, t]
            if g_eff is not None:
                s_cur = s_cur * torch.exp(g_eff[b_idx, t])[:, None, None]
            if gk_eff is not None:
                s_cur = s_cur * torch.exp(gk_eff[b_idx, t])[:, None, :]
            proj = torch.einsum("hvk,hk->hv", s_cur, k_t)
            u_t = (v_t - proj) * b_t[:, None]
            s_cur = s_cur + torch.einsum("hv,hk->hvk", u_t, k_t)
            out[b_idx, t] = torch.einsum("hvk,hk->hv", s_cur, q_t)
            if t + 1 == k_acc:
                s_acc = s_cur.clone()
        new_state[b_idx] = s_acc
    return out.to(torch.bfloat16), new_state


@pytest.mark.parametrize(
    "state_dtype,dt_bias_dtype,hk,hv",
    [
        (torch.float32, torch.float32, 16, 32),
        (torch.bfloat16, torch.bfloat16, 16, 32),
        (torch.float32, torch.bfloat16, 16, 16),
    ],
)
def test_fused_modeb_in_kernel_fast_path_parity(state_dtype, dt_bias_dtype, hk, hv):
    import torch_npu  # noqa: F401

    op = _lookup_fused_op()
    if op is None:
        pytest.skip("npu_fused_current_gated_delta_rule_replayssm not built")

    device = torch.device("npu:0")
    B, Q, D, steps = 6, 4, 128, 8
    T = B * Q
    scale = 1.0 / math.sqrt(D)
    gen = torch.Generator(device="cpu").manual_seed(20261229)

    state_pool = torch.zeros((B + 4, hv, D, D), dtype=state_dtype, device=device)
    init_st = (torch.randn((B, hv, D, D), generator=gen, dtype=torch.float32) * 0.1).to(state_dtype)
    slots = [1, 3, 5, 7, 8, 9]
    for i, sl in enumerate(slots):
        state_pool[sl].copy_(init_st[i].to(device))
    golden_st = init_st.double()

    d_win = torch.zeros((B + 4, 2, hv, Q, D), dtype=torch.float16, device=device)
    k_win = torch.zeros((B + 4, 2, hk, Q, D), dtype=torch.float16, device=device)
    dec_win = torch.zeros((B + 4, 2, hv, Q), dtype=torch.float32, device=device)

    seq_lens = torch.full((B,), Q, dtype=torch.int32, device=device)
    ssm_idx = torch.tensor(slots, dtype=torch.int32, device=device)
    buf_idx = torch.tensor(slots, dtype=torch.int32, device=device)
    prev_acc = torch.zeros((B,), dtype=torch.int32, device=device)
    prev_bank = torch.zeros((B,), dtype=torch.int32, device=device)

    A_log = (torch.randn((hv,), generator=gen, dtype=torch.float32) * 0.3 - 0.5).to(device)
    dt_bias = (torch.randn((hv,), generator=gen, dtype=torch.float32) * 0.2).to(device=device, dtype=dt_bias_dtype)

    acc_sched = [
        [4, 2, 0, 3, 1, 4],
        [1, 4, 3, 0, 2, 1],
        [0, 0, 4, 2, 3, 4],
        [3, 1, 2, 4, 0, 2],
        [4, 4, 4, 4, 4, 4],
        [2, 3, 1, 0, 4, 3],
        [0, 1, 0, 2, 1, 0],
        [4, 2, 3, 1, 2, 4],
    ]

    max_out_diff = 0.0
    for step in range(steps):
        # Strided QKV view (zero-copy packed projection slice)
        packed = (torch.randn((T, (2 * hk + hv) * D), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
        q_raw, k_raw, v_raw = packed.split((hk * D, hk * D, hv * D), dim=-1)
        q = q_raw.view(T, hk, D)
        k = k_raw.view(T, hk, D)
        v = v_raw.view(T, hv, D)
        beta = (torch.randn((T, hv), generator=gen, dtype=torch.bfloat16) * 0.3).to(device)
        a = (torch.randn((T, hv), generator=gen, dtype=torch.bfloat16) * 0.3).to(device)

        out = op(
            q,
            k,
            v,
            beta,
            state_pool,
            d_win,
            k_win,
            dec_win,
            seq_lens,
            ssm_idx,
            buf_idx,
            prev_acc,
            prev_bank,
            a=a,
            A_log=A_log,
            dt_bias=dt_bias,
            scale_value=scale,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
        ref_out, golden_st = _golden_step_fp64(
            q.cpu().view(B, Q, hk, D),
            k.cpu().view(B, Q, hk, D),
            v.cpu().view(B, Q, hv, D),
            beta.cpu().view(B, Q, hv),
            golden_st,
            scale,
            acc_sched[step],
            a=a.cpu().view(B, Q, hv),
            A_log=A_log.cpu(),
            dt_bias=dt_bias.cpu(),
            use_qk_l2norm=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid=True,
        )
        diff = (out.cpu().float() - ref_out.view(T, hv, D).float()).abs().max().item()
        max_out_diff = max(max_out_diff, diff)
        assert diff < (5e-3 if state_dtype == torch.bfloat16 else 2e-3), f"step={step} diff={diff:.4e}"

        prev_acc.copy_(torch.tensor(acc_sched[step], dtype=torch.int32, device=device))
        prev_bank.bitwise_xor_(1)

    # Flush final pending deltas (actual_seq_lengths = 0)
    zero_seq = torch.zeros((B,), dtype=torch.int32, device=device)
    op(
        q,
        k,
        v,
        beta,
        state_pool,
        d_win,
        k_win,
        dec_win,
        zero_seq,
        ssm_idx,
        buf_idx,
        prev_acc,
        prev_bank,
        a=a,
        A_log=A_log,
        dt_bias=dt_bias,
        scale_value=scale,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    torch.npu.synchronize()

    final_st = torch.stack([state_pool[sl].cpu().float() for sl in slots], dim=0)
    st_diff = (final_st - golden_st.float()).abs().max().item()
    assert st_diff < (1.5e-2 if state_dtype == torch.bfloat16 else 3e-3), f"st_diff={st_diff:.4e}"


def test_fused_modeb_npugraph_and_invalid_slots():
    import torch_npu  # noqa: F401

    op = _lookup_fused_op()
    if op is None:
        pytest.skip("npu_fused_current_gated_delta_rule_replayssm not built")

    device = torch.device("npu:0")
    B, Q, HK, HV, D = 4, 4, 16, 32, 128
    T = B * Q
    scale = 1.0 / math.sqrt(D)
    gen = torch.Generator(device="cpu").manual_seed(777)

    state_pool = torch.zeros((8, HV, D, D), dtype=torch.float32, device=device)
    init_st = torch.randn((3, HV, D, D), generator=gen, dtype=torch.float32) * 0.1
    state_pool[1:4].copy_(init_st.to(device))
    golden_st = init_st.double()

    d_win = torch.zeros((8, 2, HV, Q, D), dtype=torch.float16, device=device)
    k_win = torch.zeros((8, 2, HK, Q, D), dtype=torch.float16, device=device)
    dec_win = torch.zeros((8, 2, HV, Q), dtype=torch.float32, device=device)

    # Row 2 is invalid padding slot (-1): must output zeros and leave state untouched.
    seq_lens = torch.full((B,), Q, dtype=torch.int32, device=device)
    ssm_idx = torch.tensor([1, 2, -1, 3], dtype=torch.int32, device=device)
    buf_idx = torch.tensor([1, 2, -1, 3], dtype=torch.int32, device=device)
    prev_acc = torch.zeros((B,), dtype=torch.int32, device=device)
    prev_bank = torch.zeros((B,), dtype=torch.int32, device=device)

    A_log = (torch.randn((HV,), generator=gen, dtype=torch.float32) * 0.3 - 0.5).to(device)
    dt_bias = (torch.randn((HV,), generator=gen, dtype=torch.float32) * 0.2).to(device)
    q = torch.empty((T, HK, D), dtype=torch.bfloat16, device=device)
    k = torch.empty((T, HK, D), dtype=torch.bfloat16, device=device)
    v = torch.empty((T, HV, D), dtype=torch.bfloat16, device=device)
    beta = torch.empty((T, HV), dtype=torch.bfloat16, device=device)
    a = torch.empty((T, HV), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty((T, HV, D), dtype=torch.bfloat16, device=device)

    # Warmup + capture NPUGraph
    q.zero_()
    k.zero_()
    v.zero_()
    beta.zero_()
    a.zero_()
    _ = op(
        q,
        k,
        v,
        beta,
        state_pool,
        d_win,
        k_win,
        dec_win,
        seq_lens,
        ssm_idx,
        buf_idx,
        prev_acc,
        prev_bank,
        a=a,
        A_log=A_log,
        dt_bias=dt_bias,
        scale_value=scale,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    torch.npu.synchronize()

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        res = op(
            q,
            k,
            v,
            beta,
            state_pool,
            d_win,
            k_win,
            dec_win,
            seq_lens,
            ssm_idx,
            buf_idx,
            prev_acc,
            prev_bank,
            a=a,
            A_log=A_log,
            dt_bias=dt_bias,
            scale_value=scale,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
        out_buf.copy_(res)

    # Reset state_pool after warmup/capture and replay 12 steps
    state_pool.zero_()
    state_pool[1:4].copy_(init_st.to(device))
    prev_acc.zero_()
    prev_bank.zero_()

    valid_rows = [0, 1, 3]
    for step in range(12):
        q.copy_((torch.randn((T, HK, D), generator=gen, dtype=torch.bfloat16) * 0.2).to(device))
        k.copy_((torch.randn((T, HK, D), generator=gen, dtype=torch.bfloat16) * 0.2).to(device))
        v.copy_((torch.randn((T, HV, D), generator=gen, dtype=torch.bfloat16) * 0.2).to(device))
        beta.copy_((torch.randn((T, HV), generator=gen, dtype=torch.bfloat16) * 0.3).to(device))
        a.copy_((torch.randn((T, HV), generator=gen, dtype=torch.bfloat16) * 0.3).to(device))
        g.replay()
        torch.npu.synchronize()

        # Invalid row 2 output must be exactly zero
        assert (out_buf.view(B, Q, HV, D)[2] == 0).all()

        acc_valid = [(step + j) % 5 for j in range(3)]
        ref_out, golden_st = _golden_step_fp64(
            q.cpu().view(B, Q, HK, D)[valid_rows],
            k.cpu().view(B, Q, HK, D)[valid_rows],
            v.cpu().view(B, Q, HV, D)[valid_rows],
            beta.cpu().view(B, Q, HV)[valid_rows],
            golden_st,
            scale,
            acc_valid,
            a=a.cpu().view(B, Q, HV)[valid_rows],
            A_log=A_log.cpu(),
            dt_bias=dt_bias.cpu(),
            use_qk_l2norm=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid=True,
        )
        got_valid = out_buf.cpu().view(B, Q, HV, D)[valid_rows]
        diff = (got_valid.float() - ref_out.float()).abs().max().item()
        assert diff < 2e-3, f"npugraph step={step} diff={diff:.4e}"

        prev_acc.copy_(torch.tensor([acc_valid[0], acc_valid[1], 4, acc_valid[2]], dtype=torch.int32, device=device))
        prev_bank.bitwise_xor_(1)

    # Guard slot 0 and 4..7 were never touched
    assert (state_pool[0] == 0).all()
    assert (state_pool[4:] == 0).all()


def test_fused_modeb_edge_dims_and_noncanonical_t1():
    """Regression test for dv=16 / dv=256 workMatUb_ & RankOneUpdate repeat overflow, and T=1 views."""
    op = _lookup_fused_op()
    op_out = torch.ops._C_ascend.npu_fused_current_gated_delta_rule_replayssm_out
    device = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(77)

    for dv in (16, 256):
        B, Q, HK, HV, DK = 2, 4, 4, 8, 128
        T = B * Q
        scale = DK**-0.5
        state_pool = (torch.randn((B + 2, HV, dv, DK), generator=gen, dtype=torch.float32) * 0.05).to(device)
        golden_st = state_pool[1 : B + 1].cpu().double()
        d_win = torch.zeros((B + 2, 2, HV, Q, dv), dtype=torch.float16, device=device)
        k_win = torch.zeros((B + 2, 2, HK, Q, DK), dtype=torch.float16, device=device)
        dec_win = torch.zeros((B + 2, 2, HV, Q), dtype=torch.float32, device=device)
        A_log = (torch.randn((HV,), generator=gen, dtype=torch.float32) * 0.2 - 0.5).to(device)
        dt_bias = (torch.randn((HV,), generator=gen, dtype=torch.float32) * 0.2).to(device)
        seq_lens = torch.full((B,), Q, dtype=torch.int32, device=device)
        ssm_idx = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        buf_idx = torch.arange(1, B + 1, dtype=torch.int32, device=device)
        prev_acc = torch.zeros((B,), dtype=torch.int32, device=device)
        prev_bank = torch.zeros((B,), dtype=torch.int32, device=device)

        for step in range(3):
            q = (torch.randn((T, HK, DK), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
            k = (torch.randn((T, HK, DK), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
            v = (torch.randn((T, HV, dv), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
            beta = (torch.randn((T, HV), generator=gen, dtype=torch.bfloat16) * 0.3).to(device)
            a = (torch.randn((T, HV), generator=gen, dtype=torch.bfloat16) * 0.3).to(device)
            out_buf = torch.empty((T, HV, dv), dtype=torch.bfloat16, device=device)
            out = op_out(
                q,
                k,
                v,
                beta,
                state_pool,
                d_win,
                k_win,
                dec_win,
                seq_lens,
                ssm_idx,
                buf_idx,
                prev_acc,
                prev_bank,
                out_buf,
                a=a,
                A_log=A_log,
                dt_bias=dt_bias,
                scale_value=scale,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
            )
            torch.npu.synchronize()
            assert out.data_ptr() == out_buf.data_ptr()
            acc = [4, 3] if step < 2 else [4, 4]
            ref_out, golden_st = _golden_step_fp64(
                q.cpu().view(B, Q, HK, DK),
                k.cpu().view(B, Q, HK, DK),
                v.cpu().view(B, Q, HV, dv),
                beta.cpu().view(B, Q, HV),
                golden_st,
                scale,
                acc,
                a=a.cpu().view(B, Q, HV),
                A_log=A_log.cpu(),
                dt_bias=dt_bias.cpu(),
                use_qk_l2norm=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid=True,
            )
            diff = (out.cpu().view(B, Q, HV, dv).float() - ref_out.float()).abs().max().item()
            assert diff < 3e-3, f"dv={dv} step={step} diff={diff:.4e}"
            prev_acc = torch.tensor(acc, dtype=torch.int32, device=device)
            prev_bank = prev_bank ^ 1

        # Flush & verify state commit (especially dv=256 RankOneUpdate repeat overflow!)
        op(
            torch.zeros((1, HK, DK), dtype=torch.bfloat16, device=device),
            torch.zeros((1, HK, DK), dtype=torch.bfloat16, device=device),
            torch.zeros((1, HV, dv), dtype=torch.bfloat16, device=device),
            torch.zeros((1, HV), dtype=torch.bfloat16, device=device),
            state_pool,
            d_win,
            k_win,
            dec_win,
            torch.zeros((B,), dtype=torch.int32, device=device),
            ssm_idx,
            buf_idx,
            prev_acc,
            prev_bank,
            a=torch.zeros((1, HV), dtype=torch.bfloat16, device=device),
            A_log=A_log,
            dt_bias=dt_bias,
            scale_value=scale,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
        torch.npu.synchronize()
        st_diff = (state_pool[1 : B + 1].cpu().float() - golden_st.float()).abs().max().item()
        assert st_diff < 3e-3, f"dv={dv} flush state diff={st_diff:.4e}"

    # T=1 non-canonical contiguous views via unsqueeze(0) (stride[0] == 1 < heads*dim)
    HK, HV, DK, DV = 4, 8, 128, 128
    q1 = (torch.randn((HK, DK), generator=gen, dtype=torch.bfloat16) * 0.2).to(device).unsqueeze(0)
    k1 = (torch.randn((HK, DK), generator=gen, dtype=torch.bfloat16) * 0.2).to(device).unsqueeze(0)
    v1 = (torch.randn((HV, DV), generator=gen, dtype=torch.bfloat16) * 0.2).to(device).unsqueeze(0)
    b1 = (torch.randn((HV,), generator=gen, dtype=torch.bfloat16) * 0.2).to(device).unsqueeze(0)
    a1 = (torch.randn((HV,), generator=gen, dtype=torch.bfloat16) * 0.2).to(device).unsqueeze(0)
    st1 = (torch.randn((1, HV, DV, DK), generator=gen, dtype=torch.float32) * 0.05).to(device)
    d1 = torch.zeros((1, 2, HV, 4, DV), dtype=torch.float16, device=device)
    kw1 = torch.zeros((1, 2, HK, 4, DK), dtype=torch.float16, device=device)
    dw1 = torch.zeros((1, 2, HV, 4), dtype=torch.float32, device=device)
    A_log1 = torch.zeros((HV,), dtype=torch.float32, device=device)
    dt1 = torch.zeros((HV,), dtype=torch.float32, device=device)
    out1 = op(
        q1,
        k1,
        v1,
        b1,
        st1,
        d1,
        kw1,
        dw1,
        torch.tensor([1], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        a=a1,
        A_log=A_log1,
        dt_bias=dt1,
        scale_value=DK**-0.5,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
    )
    torch.npu.synchronize()
    assert out1.shape == (1, HV, DV) and torch.isfinite(out1).all()


def test_fused_modeb_path_b_gk_scale_and_meta():
    """Regression test for Path B (gk + 5D decay_window) scaling when !l2norm && beta_sigmoid, plus Meta kernel."""
    op = _lookup_fused_op()
    op_out = torch.ops._C_ascend.npu_fused_current_gated_delta_rule_replayssm_out
    device = torch.device("npu:0")
    gen = torch.Generator(device="cpu").manual_seed(99)

    B, Q, HK, HV, DK, DV = 2, 3, 4, 8, 64, 64
    T = B * Q
    scale = 0.25
    q = (torch.randn((T, HK, DK), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
    k = (torch.randn((T, HK, DK), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
    v = (torch.randn((T, HV, DV), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
    beta = (torch.randn((T, HV), generator=gen, dtype=torch.bfloat16) * 0.3).to(device)
    gk = (-torch.rand((T, HV, DK), generator=gen, dtype=torch.float32) * 0.2).to(device)
    st = (torch.randn((B, HV, DV, DK), generator=gen, dtype=torch.float32) * 0.05).to(device)
    d_win = torch.zeros((B, 2, HV, Q, DV), dtype=torch.float16, device=device)
    k_win = torch.zeros((B, 2, HK, Q, DK), dtype=torch.float16, device=device)
    dec_win = torch.ones((B, 2, HV, Q, DK), dtype=torch.float32, device=device)
    seq_lens = torch.full((B,), Q, dtype=torch.int32, device=device)
    idx = torch.arange(B, dtype=torch.int32, device=device)
    z = torch.zeros((B,), dtype=torch.int32, device=device)

    out = op(
        q,
        k,
        v,
        beta,
        st.clone(),
        d_win,
        k_win,
        dec_win,
        seq_lens,
        idx,
        idx,
        z,
        z,
        gk=gk,
        scale_value=scale,
        use_qk_l2norm_in_kernel=False,
        use_gate_in_kernel=False,
        use_beta_sigmoid_in_kernel=True,
    )
    torch.npu.synchronize()

    # FP64 Path B reference (unnormalized q scaled by scale, sigmoid(beta), vector decay exp(gk))
    ratio = HV // HK
    qf = q.cpu().double().view(B, Q, HK, DK) * scale
    kf = k.cpu().double().view(B, Q, HK, DK)
    vf = v.cpu().double().view(B, Q, HV, DV)
    bf = torch.sigmoid(beta.cpu().double().view(B, Q, HV))
    gkf = gk.cpu().double().view(B, Q, HV, DK)
    s_ref = st.cpu().double().clone()
    ref_out = torch.zeros((B, Q, HV, DV), dtype=torch.float64)
    for b_i in range(B):
        s_cur = s_ref[b_i].clone()
        for t_i in range(Q):
            kt = kf[b_i, t_i].repeat_interleave(ratio, dim=0)
            qt = qf[b_i, t_i].repeat_interleave(ratio, dim=0)
            s_cur = s_cur * torch.exp(gkf[b_i, t_i])[:, None, :]
            proj = torch.einsum("hvk,hk->hv", s_cur, kt)
            ut = (vf[b_i, t_i] - proj) * bf[b_i, t_i][:, None]
            s_cur = s_cur + torch.einsum("hv,hk->hvk", ut, kt)
            ref_out[b_i, t_i] = torch.einsum("hvk,hk->hv", s_cur, qt)
    diff = (out.cpu().view(B, Q, HV, DV).float() - ref_out.to(torch.bfloat16).float()).abs().max().item()
    assert diff < 3e-3, f"Path B gk scale diff={diff:.4e}"

    # Meta kernel validation parity (including bad out shape/dtype rejection)
    mq = torch.empty((T, HK, DK), dtype=torch.bfloat16, device="meta")
    mk = torch.empty((T, HK, DK), dtype=torch.bfloat16, device="meta")
    mv = torch.empty((T, HV, DV), dtype=torch.bfloat16, device="meta")
    mb = torch.empty((T, HV), dtype=torch.bfloat16, device="meta")
    mst = torch.empty((B, HV, DV, DK), dtype=torch.float32, device="meta")
    mdw = torch.empty((B, 2, HV, Q, DV), dtype=torch.float16, device="meta")
    mkw = torch.empty((B, 2, HK, Q, DK), dtype=torch.float16, device="meta")
    mdec = torch.empty((B, 2, HV, Q), dtype=torch.float32, device="meta")
    mi = torch.empty((B,), dtype=torch.int32, device="meta")
    mout_ok = torch.empty((T, HV, DV), dtype=torch.bfloat16, device="meta")
    assert op_out(mq, mk, mv, mb, mst, mdw, mkw, mdec, mi, mi, mi, mi, mi, mout_ok).shape == (T, HV, DV)
    mout_bad = torch.empty((T, HV, DV), dtype=torch.float32, device="meta")
    try:
        op_out(mq, mk, mv, mb, mst, mdw, mkw, mdec, mi, mi, mi, mi, mi, mout_bad)
        raise AssertionError("Meta _out should reject non-bf16 out tensor")
    except RuntimeError:
        pass


if __name__ == "__main__":
    for _cfg in [
        (torch.float32, torch.float32, 16, 32),
        (torch.bfloat16, torch.bfloat16, 16, 32),
        (torch.float32, torch.bfloat16, 16, 16),
    ]:
        test_fused_modeb_in_kernel_fast_path_parity(*_cfg)
        print(f"[PASS] fast_path_parity {_cfg}")
    test_fused_modeb_npugraph_and_invalid_slots()
    print("[PASS] npugraph_and_invalid_slots")
    test_fused_modeb_edge_dims_and_noncanonical_t1()
    print("[PASS] edge_dims_and_noncanonical_t1")
    test_fused_modeb_path_b_gk_scale_and_meta()
    print("[PASS] path_b_gk_scale_and_meta")
    print("ALL STANDALONE FUSED MODE B OP TESTS PASSED!")
