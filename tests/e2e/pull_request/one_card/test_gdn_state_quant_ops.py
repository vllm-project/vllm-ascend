# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""A2 one-card L1 hard gate for the fused int8 GDN decode recurrent operator.

11 parameterized cases carried over from the standalone L1 comparison suite
(``cann-op-dev`` node 2.2 ``l1_compare.py``), re-hosted against the in-tree
operator (``torch.ops._C_ascend.npu_gdn_fused_recurrent_quant``):

* ``golden``: torch dequant -> stock fla_npu recurrent kernel on an fp32
  scratch -> torch quant. Only available for Dk == Dv == 128 (stock kernel
  contract); the fused op must stay within one quantization step of it.
* ``torch_ref``: pure-torch fp32 reference of the kernel math order + the
  same quant formula. Works for every shape; rel-err <= 1/254.

Case mapping notes:
* ``wrapper_rejects_oob`` from the standalone suite (ctypes wrapper debug
  validation) maps to the in-tree Python wrapper precondition checks
  (``vllm_ascend.ops.gdn_fused_recurrent.fused_recurrent_decode``); the
  kernel itself keeps the OOB-slot skip semantics proven by
  ``test_illegal_indices``.
"""

import hashlib
import math

import pytest
import torch

from vllm_ascend.ops.gdn_fused_recurrent import fused_recurrent_decode

REL_ERR_LIMIT = 1.0 / 254.0  # one int8 quantization step / bf16 granularity
QMAX = 127.0


@pytest.fixture(scope="module", autouse=True)
def _require_fused_op():
    # Registration must happen in this pytest process, as in worker startup.
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        pytest.skip("vllm-ascend custom ops extension not available on this runner")
    if not hasattr(torch.ops, "_C_ascend") or not hasattr(torch.ops._C_ascend, "npu_gdn_fused_recurrent_quant"):
        pytest.skip("fused GDN operator not compiled into the extension")


def _fused_op():
    return torch.ops._C_ascend.npu_gdn_fused_recurrent_quant


# ---------------------------------------------------------------------------
# references (same formulas as the standalone suite)
# ---------------------------------------------------------------------------


def dequant_torch(state_i8, scale):
    return state_i8.to(torch.float32) * scale


def quant_torch(state_f32):
    amax = state_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / QMAX, torch.ones_like(amax))
    d = state_f32 / scale
    q = torch.where(d >= 0, torch.floor(d + 0.5), torch.ceil(d - 0.5))
    q = q.clamp(-QMAX, QMAX).to(torch.int8)
    return q, scale


def run_torch_ref(
    q, k, v, beta, state_i8, scale, cu_seqlens, indices, num_accepted_tokens=None, g=None, gk=None, scale_value=1.0
):
    """Pure-torch fp32 reference of the kernel math order."""
    device = q.device
    t, nk, dk = q.shape
    _, nv, dv = v.shape
    s_block = state_i8.shape[0]
    state_work_pool = dequant_torch(state_i8, scale)
    out = torch.empty((t, nv, dv), dtype=torch.bfloat16, device=device)
    new_i8 = state_i8.clone()
    new_scale = scale.clone()

    accepted_list = [int(x) for x in num_accepted_tokens.tolist()] if num_accepted_tokens is not None else None
    cu = [int(x) for x in cu_seqlens.tolist()]
    indices_list = [int(x) for x in indices.tolist()]

    for b in range(len(cu) - 1):
        seq_len = cu[b + 1] - cu[b]
        if seq_len <= 0:
            continue
        if seq_len > 8:  # kernel MAX_MTP: silently returns
            return None
        seq0 = cu[b]
        state_token_idx = seq0 if accepted_list is None else seq0 + accepted_list[b] - 1
        init_slot = indices_list[state_token_idx]
        if init_slot < 0 or init_slot >= s_block:
            continue  # skip sequence (documented OOB semantics)
        state_work = state_work_pool[init_slot].clone()
        for t_i in range(seq0, cu[b + 1]):
            for h in range(nv):
                kh = h // (nv // nk)
                if g is not None:
                    state_work[h] = state_work[h] * math.exp(float(g[t_i, h]))
                if gk is not None:
                    state_work[h] = state_work[h] * torch.exp(gk[t_i, kh].to(torch.float32))
                k_w = k[t_i, kh].to(torch.float32)
                delta = (state_work[h] * k_w).sum(dim=-1)
                attn = v[t_i, h].to(torch.float32) - delta
                delta = attn * beta[t_i, h].to(torch.float32)
                state_work[h] = state_work[h] + delta[:, None] * k_w[None, :]
                attn2 = (state_work[h] * (q[t_i, kh].to(torch.float32) * scale_value)).sum(dim=-1)
                out[t_i, h] = attn2.to(torch.bfloat16)
                slot = indices_list[t_i]
                if 0 <= slot < s_block:
                    q_i8, q_scale = quant_torch(state_work[h])
                    new_i8[slot, h] = q_i8
                    new_scale[slot, h] = q_scale
    return out, new_i8, new_scale


def run_golden_path(
    q, k, v, beta, state_i8, scale, cu_seqlens, indices, num_accepted_tokens=None, g=None, gk=None, scale_value=1.0
):
    """torch dequant -> stock torch_npu recurrent kernel (fp32 scratch) -> torch quant.

    Only available for Dk == Dv == 128: the stock kernel validates the dims.
    Mirrors the standalone L1 suite's golden path exactly
    (torch_npu.npu_recurrent_gated_delta_rule, gk expanded to per-v-head rows).
    """
    if k.shape[-1] != 128 or v.shape[-1] != 128:
        return None
    import torch_npu

    if gk is not None and gk.shape[1] != v.shape[1]:
        # The stock kernel validates gk as [T, NV, Dk] (one gate row per value
        # head); expand each k-head row to its v-heads -- same math.
        reps = v.shape[1] // gk.shape[1]
        gk = gk.repeat_interleave(reps, dim=1).contiguous()

    state_f32 = dequant_torch(state_i8, scale).contiguous()
    out = torch_npu.npu_recurrent_gated_delta_rule(
        q,
        k,
        v,
        state_f32,
        beta=beta,
        scale=scale_value,
        actual_seq_lengths=cu_seqlens,
        ssm_state_indices=indices,
        num_accepted_tokens=num_accepted_tokens,
        g=g,
        gk=gk,
    )
    new_i8, new_scale = quant_torch(state_f32)
    # Keep untouched pool rows bit-exact (only rows the update actually
    # changed are requantized).
    orig_f32 = dequant_torch(state_i8, scale)
    row_changed = (state_f32 != orig_f32).any(dim=-1)
    new_i8 = torch.where(row_changed.unsqueeze(-1), new_i8, state_i8)
    new_scale = torch.where(row_changed.unsqueeze(-1), new_scale, scale)
    return out, new_i8, new_scale


# ---------------------------------------------------------------------------
# comparison helpers
# ---------------------------------------------------------------------------


def rel_err(a, b):
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    denom = b.abs() + 1e-30
    return float(((a - b).abs() / denom).max())


def state_int8_maxabsdiff(m_i8, r_i8):
    if m_i8.shape != r_i8.shape:
        return None
    return int((m_i8.to(torch.int16) - r_i8.to(torch.int16)).abs().max())


def assert_case_ok(mine, golden, torch_ref_out, *, steps=1):
    """Same thresholds as the standalone suite's pass_case()."""
    m_out, m_i8, m_scale = mine
    assert not torch.isnan(m_out).any() and not torch.isinf(m_out).any()
    int8_tol = 1 + steps
    if torch_ref_out is not None:
        r_out, r_i8, r_scale = torch_ref_out
        assert rel_err(m_out, r_out) <= REL_ERR_LIMIT
        assert state_int8_maxabsdiff(m_i8, r_i8) <= int8_tol
        assert rel_err(m_scale, r_scale) <= REL_ERR_LIMIT
    if golden is not None:
        g_out, g_i8, g_scale = golden
        if not torch.equal(m_out, g_out):
            assert rel_err(m_out, g_out) <= REL_ERR_LIMIT
        assert state_int8_maxabsdiff(m_i8, g_i8) <= int8_tol
        assert rel_err(m_scale, g_scale) <= REL_ERR_LIMIT


# ---------------------------------------------------------------------------
# input builder
# ---------------------------------------------------------------------------


def build_inputs(*, t, b, nk, nv, dk, dv, s_block, seed=7, g_mode="g", accepted=None, seq_lens=None, index_jitter=None):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq_lens = seq_lens or [1] * b
    cu = [0]
    for length in seq_lens:
        cu.append(cu[-1] + length)
    cu_t = torch.tensor(cu, dtype=torch.int32, device="npu")
    # Production actual_seq_lengths format consumed by the fused kernel, the
    # stock kernel and vllm-ascend alike: [query_start_loc[0], per-sequence
    # lengths...] -- a hybrid table, NOT the prefix-sum cu_t.
    asl_t = torch.tensor([cu[0]] + [int(x) for x in seq_lens], dtype=torch.int32, device="npu")

    def rnd(*shape, dtype=torch.float32, scale=1.0):
        x = torch.randn(*shape, generator=gen) * scale
        return x.to(dtype).to("npu")

    q = rnd(t, nk, dk, dtype=torch.bfloat16)
    k = rnd(t, nk, dk, dtype=torch.bfloat16)
    v = rnd(t, nv, dv, dtype=torch.bfloat16)
    beta = torch.sigmoid(torch.randn(t, nv, generator=gen)).to(torch.bfloat16).to("npu")
    g = (-torch.rand(t, nv, generator=gen) * 0.5).to(torch.float32).to("npu") if g_mode == "g" else None
    gk = (-torch.rand(t, nk, dk, generator=gen) * 0.5).to(torch.float32).to("npu") if g_mode == "gk" else None
    accepted_t = torch.tensor(accepted, dtype=torch.int32, device="npu") if accepted is not None else None
    slots = torch.randperm(s_block, generator=gen)[:t].tolist()
    if index_jitter is not None:
        for pos, slot in index_jitter.items():
            slots[pos] = slot
    indices = torch.tensor(slots, dtype=torch.int32, device="npu")

    state_i8 = torch.randint(-127, 128, (s_block, nv, dv, dk), generator=gen).to(torch.int8).to("npu")
    scale = (torch.rand(s_block, nv, dv, 1, generator=gen) * 0.9 + 0.1).to(torch.float32).to("npu")
    return dict(
        q=q,
        k=k,
        v=v,
        beta=beta,
        g=g,
        gk=gk,
        cu=cu_t,
        asl=asl_t,
        indices=indices,
        accepted=accepted_t,
        state_i8=state_i8,
        scale=scale,
    )


def run_fused(inp, scale_value=1.0):
    state = inp["state_i8"].clone()
    scale = inp["scale"].clone()
    out, state, scale = _fused_op()(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["beta"],
        state,
        scale,
        inp.get("asl", inp["cu"]),
        inp["indices"],
        inp["g"],
        inp["gk"],
        inp["accepted"],
        scale_value,
    )
    torch.npu.synchronize()
    return out, state, scale


def run_golden(inp, scale_value=1.0):
    return run_golden_path(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["beta"],
        inp["state_i8"],
        inp["scale"],
        inp.get("asl", inp["cu"]),
        inp["indices"],
        inp["accepted"],
        inp["g"],
        inp["gk"],
        scale_value,
    )


def run_ref(inp, scale_value=1.0):
    torch.npu.synchronize()
    return run_torch_ref(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["beta"],
        inp["state_i8"],
        inp["scale"],
        inp["cu"],
        inp["indices"],
        inp["accepted"],
        inp["g"],
        inp["gk"],
        scale_value,
    )


# ---------------------------------------------------------------------------
# cases 1-11
# ---------------------------------------------------------------------------


def test_smoke():
    """Small decode smoke: B=4, T=4, g path, 128/128."""
    inp = build_inputs(t=4, b=4, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=11)
    assert_case_ok(run_fused(inp), run_golden(inp), run_ref(inp))


def test_shape27b_gk():
    """27B layout [S,8,128,128], Nk=2, B=8 decode tokens, gk path."""
    inp = build_inputs(t=8, b=8, nk=2, nv=8, dk=128, dv=128, s_block=16, seed=23, g_mode="gk")
    assert_case_ok(run_fused(inp), run_golden(inp), run_ref(inp))


def test_small_dk64_dv32():
    """Non-128 dims (Dk=64, Dv=32): vStep/prefill-block edges (no golden:
    the stock kernel rejects Dk != 128)."""
    inp = build_inputs(t=4, b=4, nk=1, nv=2, dk=64, dv=32, s_block=8, seed=31)
    assert_case_ok(run_fused(inp), None, run_ref(inp))


def test_recursion16():
    """16 decode steps feeding the int8 pool back in; the per-step requant
    divergence must stay at the single-step gap (no depth growth)."""
    inp0 = build_inputs(t=1, b=1, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=41)
    state, scale = inp0["state_i8"].clone(), inp0["scale"].clone()
    g_state, g_scale = inp0["state_i8"].clone(), inp0["scale"].clone()
    max_out_err = 0.0
    max_state_diff = 0
    max_scale_err = 0.0
    for step in range(16):
        inp = dict(inp0)
        inp["state_i8"], inp["scale"] = state, scale
        mine = run_fused(inp)
        inp_g = dict(inp0)
        inp_g["state_i8"], inp_g["scale"] = g_state, g_scale
        golden = run_golden(inp_g)
        state, scale = mine[1], mine[2]
        g_state, g_scale = golden[1], golden[2]
        max_state_diff = max(max_state_diff, state_int8_maxabsdiff(state, g_state))
        max_scale_err = max(max_scale_err, rel_err(scale, g_scale))
        max_out_err = max(max_out_err, rel_err(mine[0], golden[0]))
    assert max_state_diff <= 2
    assert max_scale_err <= REL_ERR_LIMIT
    assert max_out_err <= REL_ERR_LIMIT


def test_repeat100():
    """Two identical 100-call chains must be bit-identical (determinism /
    no state leakage), including the fp32 overflow window (~step 19-21)."""
    inp0 = build_inputs(t=2, b=2, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=53)
    finals = []
    for _run_id in range(2):
        state, scale = inp0["state_i8"].clone(), inp0["scale"].clone()
        for _ in range(100):
            inp = dict(inp0)
            inp["state_i8"], inp["scale"] = state, scale
            _, state, scale = run_fused(inp)
        h = hashlib.sha256()
        h.update(state.cpu().numpy().tobytes())
        h.update(scale.cpu().numpy().tobytes())
        finals.append((state.clone(), scale.clone(), h.hexdigest()))
    assert finals[0][2] == finals[1][2]
    assert torch.equal(finals[0][0].view(torch.uint8), finals[1][0].view(torch.uint8))
    assert torch.equal(finals[0][1].view(torch.uint8), finals[1][1].view(torch.uint8))


def test_zero_state():
    """All-zero int8 state: dequant=0 -> first-step attn = beta*v path;
    zero-amax rows keep scale 1.0."""
    inp = build_inputs(t=4, b=4, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=61)
    inp["state_i8"] = torch.zeros_like(inp["state_i8"])
    inp["scale"] = torch.ones_like(inp["scale"])
    assert_case_ok(run_fused(inp), run_golden(inp), run_ref(inp))


def test_extreme_amax():
    """Extreme amax: rows with ~1e30 and ~1e-30 dequant magnitudes."""
    inp = build_inputs(t=4, b=4, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=71)
    huge_scale = torch.full((2, inp["state_i8"].shape[1], inp["state_i8"].shape[2], 1), 1e30 / 127.0)
    inp["scale"][:2] = huge_scale.to(torch.float32).to("npu")
    inp["state_i8"][:2] = torch.randint(-127, 128, inp["state_i8"][:2].shape).to(torch.int8).to("npu")
    tiny_scale = torch.full((2, inp["state_i8"].shape[1], inp["state_i8"].shape[2], 1), 1e-32)
    inp["scale"][2:4] = tiny_scale.to(torch.float32).to("npu")
    mine = run_fused(inp)
    assert bool(torch.isfinite(mine[1].to(torch.float32) * mine[2]).all())
    assert_case_ok(mine, run_golden(inp), run_ref(inp))


def test_illegal_indices():
    """OOB per-token slots: no crash, untouched pool rows, quanta-level match
    on legal rows."""
    s_block = 8
    inp = build_inputs(t=4, b=4, nk=2, nv=4, dk=128, dv=128, s_block=s_block, seed=83)
    # token0: slot 0 (legal), token1: s_block (OOB), token2: -1 (OOB), token3: slot 1 (legal)
    inp["indices"] = torch.tensor([0, s_block, -1, 1], dtype=torch.int32, device="npu")
    before_state = inp["state_i8"].clone()
    before_scale = inp["scale"].clone()
    mine = run_fused(inp)
    ref = run_ref(inp)
    legal_tokens = [0, 3]
    assert ~torch.isnan(mine[0][legal_tokens]).any() and ~torch.isinf(mine[0][legal_tokens]).any()

    def slot_matches(slot):
        d = state_int8_maxabsdiff(mine[1][slot], ref[1][slot])
        s = rel_err(mine[2][slot], ref[2][slot])
        return d is not None and d <= 2 and s <= REL_ERR_LIMIT

    assert slot_matches(0)
    assert slot_matches(1)
    # untouched rows must stay untouched
    assert torch.equal(mine[1][2:], before_state[2:])
    assert torch.equal(mine[2][2:], before_scale[2:])


def test_wrapper_rejects_bad_pool():
    """In-tree wrapper precondition checks raise before any launch (maps the
    standalone suite's wrapper_rejects_oob debug-flag case)."""
    inp = build_inputs(t=2, b=2, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=91)
    with pytest.raises(RuntimeError, match="int8 quantized pool"):
        fused_recurrent_decode(
            inp["q"],
            inp["k"],
            inp["v"],
            inp["beta"],
            inp["state_i8"].to(torch.float32),
            inp["scale"],
            inp["asl"],
            inp["indices"],
        )
    with pytest.raises(RuntimeError, match="contiguous"):
        padded = torch.zeros(inp["state_i8"].shape[0] * 2, *inp["state_i8"].shape[1:], dtype=torch.int8, device="npu")
        fused_recurrent_decode(
            inp["q"],
            inp["k"],
            inp["v"],
            inp["beta"],
            padded[::2],
            inp["scale"],
            inp["asl"],
            inp["indices"],
        )


def test_accepted_tokens():
    """MTP: num_accepted_tokens steers the init-state read (stateTokenIdx)."""
    inp = build_inputs(t=4, b=2, nk=2, nv=4, dk=128, dv=128, s_block=16, seed=97, seq_lens=[2, 2], accepted=[2, 1])
    assert_case_ok(run_fused(inp), run_golden(inp), run_ref(inp), steps=2)


def test_scale_attr():
    """scale_value attr (q pre-scale) 0.5."""
    inp = build_inputs(t=4, b=4, nk=2, nv=4, dk=128, dv=128, s_block=8, seed=103)
    assert_case_ok(run_fused(inp, scale_value=0.5), run_golden(inp, scale_value=0.5), run_ref(inp, scale_value=0.5))
