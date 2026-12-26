# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Long-run drift gate for the GDN int8 state pool (L2, one card).

Default form is the CI-smoke reduced-parameter gate: 512 decode steps with
checkpointed whole-pool comparisons. The full 16384-step gate from the
standalone drift suite is opt-in via ``VLLM_GDN_L2_FULL_STEPS=16384``
(nightly/local; measured ~507s there).

Chains:
* ``fused``  : per-step ``torch.ops._C_ascend.npu_gdn_fused_recurrent_quant``
  on the int8 pool (in-kernel dequant / fp32 math / per-step requant).
* ``cycle``  : the scratch-cycle reference the framework runs without the
  fused switch — quant_decode_begin (dequant gather) -> stock fla_npu
  recurrent kernel on the fp32 scratch -> quant_decode_commit (requant).
* ``torch``  : pure-torch fp32 reference chain, stepped alongside for the
  first ``_TORCH_REF_STEPS`` steps only (host loop; not a timing gate).

Assertions:
* determinism: each chain run twice — whole-pool sha256 bitwise identical,
  outputs bitwise identical (no cross-step state leakage);
* fused-vs-cycle agreement at every checkpoint: state quanta <= 2 and out
  rel-err <= 1/254 — the L1 recursion16 case bounds the two requantization
  schedules' gap at the single-step quant-implementation divergence with no
  depth growth, so the same thresholds hold along the whole chain;
* fused/cycle vs the pure-torch reference over the short reference window.
"""

import hashlib
import math
import os

import pytest
import torch

from vllm_ascend.ops.gdn_state_quant import quant_decode_begin, quant_decode_commit

REL_ERR_LIMIT = 1.0 / 254.0
QMAX = 127.0
SEED = 20260910
DEFAULT_STEPS = 512
FULL_STEPS_ENV = "VLLM_GDN_L2_FULL_STEPS"
CHECKPOINT_EVERY = 64
_TORCH_REF_STEPS = 32  # host-loop reference stays short by design

NK, NV, DK, DV = 2, 4, 128, 128
S_BLOCK = 8


@pytest.fixture(scope="module", autouse=True)
def _require_fused_op():
    # Registration must happen in this pytest process, as in worker startup.
    from vllm_ascend.utils import enable_custom_op

    if not enable_custom_op():
        pytest.skip("vllm-ascend custom ops extension not available on this runner")
    if not hasattr(torch.ops, "_C_ascend") or not hasattr(torch.ops._C_ascend, "npu_gdn_fused_recurrent_quant"):
        pytest.skip("fused GDN operator not compiled into the extension")


# ---------------------------------------------------------------------------
# quantization formulas (same as the L1 suite)
# ---------------------------------------------------------------------------


def quant_torch(state_f32):
    amax = state_f32.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / QMAX, torch.ones_like(amax))
    d = state_f32 / scale
    q = torch.where(d >= 0, torch.floor(d + 0.5), torch.ceil(d - 0.5))
    q = q.clamp(-QMAX, QMAX).to(torch.int8)
    return q, scale


def dequant_torch(state_i8, scale):
    return state_i8.to(torch.float32) * scale


def rel_err(a, b):
    a = a.to(torch.float32)
    b = b.to(torch.float32)
    return float(((a - b).abs() / (b.abs() + 1e-30)).max())


def state_int8_maxabsdiff(m_i8, r_i8):
    return int((m_i8.to(torch.int16) - r_i8.to(torch.int16)).abs().max())


def pool_digest(state_i8, scale):
    h = hashlib.sha256()
    h.update(state_i8.cpu().numpy().tobytes())
    h.update(scale.cpu().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# inputs: a fixed single-sequence decode stream (steady decode, no MTP)
# ---------------------------------------------------------------------------


def build_stream(steps):
    gen = torch.Generator(device="cpu").manual_seed(SEED)

    def rnd(*shape, dtype=torch.float32, scale=1.0):
        x = torch.randn(*shape, generator=gen) * scale
        return x.to(dtype).to("npu")

    q = rnd(steps, NK, DK, dtype=torch.bfloat16)
    k = rnd(steps, NK, DK, dtype=torch.bfloat16)
    v = rnd(steps, NV, DV, dtype=torch.bfloat16)
    beta = torch.sigmoid(torch.randn(steps, NV, generator=gen)).to(torch.bfloat16).to("npu")
    g = (-torch.rand(steps, NV, generator=gen) * 0.5).to(torch.float32).to("npu")
    slot = int(torch.randint(1, S_BLOCK, (1,), generator=gen))
    indices = torch.tensor([slot], dtype=torch.int32, device="npu")
    asl = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    state_i8 = torch.randint(-127, 128, (S_BLOCK, NV, DV, DK), generator=gen).to(torch.int8).to("npu")
    scale = (torch.rand(S_BLOCK, NV, DV, 1, generator=gen) * 0.9 + 0.1).to(torch.float32).to("npu")
    return q, k, v, beta, g, indices, asl, state_i8, scale


# ---------------------------------------------------------------------------
# chains
# ---------------------------------------------------------------------------


def run_fused_chain(q, k, v, beta, g, indices, asl, state_i8, scale, on_checkpoint=None):
    state, sc = state_i8.clone(), scale.clone()
    out = torch.empty(q.shape[0], NV, DV, dtype=torch.bfloat16, device="npu")
    for t_i in range(q.shape[0]):
        out[t_i], state, sc = torch.ops._C_ascend.npu_gdn_fused_recurrent_quant(
            q[t_i : t_i + 1],
            k[t_i : t_i + 1],
            v[t_i : t_i + 1],
            beta[t_i : t_i + 1],
            state,
            sc,
            asl,
            indices[t_i : t_i + 1],
            g[t_i : t_i + 1],
            None,
            None,
            1.0,
        )
        if on_checkpoint is not None and (t_i + 1) % CHECKPOINT_EVERY == 0:
            on_checkpoint(t_i + 1, out[t_i], state, sc)
    torch.npu.synchronize()
    return out, state, sc


def run_cycle_chain(q, k, v, beta, g, indices, asl, state_i8, scale, on_checkpoint=None):
    """quant_decode_begin -> stock fla_npu kernel on the fp32 scratch ->
    quant_decode_commit, i.e. the framework's scratch cycle."""
    from fla_npu.ops.ascendc import recurrent_gated_delta_rule

    state, sc = state_i8.clone(), scale.clone()
    out = torch.empty(q.shape[0], NV, DV, dtype=torch.bfloat16, device="npu")
    for t_i in range(q.shape[0]):
        rows, remap = quant_decode_begin(state, sc, indices)
        out[t_i] = recurrent_gated_delta_rule(
            q[t_i : t_i + 1],
            k[t_i : t_i + 1],
            v[t_i : t_i + 1],
            rows,
            beta=beta[t_i : t_i + 1],
            scale=1.0,
            actual_seq_lengths=asl,
            ssm_state_indices=remap.to(torch.int32),
            g=g[t_i : t_i + 1],
            gk=None,
        ).squeeze(0)
        quant_decode_commit(state, sc, indices, rows)
        if on_checkpoint is not None and (t_i + 1) % CHECKPOINT_EVERY == 0:
            on_checkpoint(t_i + 1, out[t_i], state, sc)
    torch.npu.synchronize()
    return out, state, sc


def run_torch_ref_chain(q, k, v, beta, g, indices, asl, state_i8, scale):
    """Pure-torch fp32 reference stepped alongside (host loop)."""
    slot = int(indices[0])
    state_work = dequant_torch(state_i8[slot], scale[slot]).clone()  # [Nv, Dv, Dk]
    out = torch.empty(q.shape[0], NV, DV, dtype=torch.bfloat16, device="npu")
    for t_i in range(q.shape[0]):
        for h in range(NV):
            kh = h // (NV // NK)
            state_work[h] = state_work[h] * math.exp(float(g[t_i, h]))
            k_w = k[t_i, kh].to(torch.float32)
            delta = (state_work[h] * k_w).sum(dim=-1)
            attn = v[t_i, h].to(torch.float32) - delta
            state_work[h] = state_work[h] + (attn * beta[t_i, h].to(torch.float32))[:, None] * k_w[None, :]
            out[t_i, h] = (state_work[h] * (q[t_i, kh].to(torch.float32))).sum(dim=-1).to(torch.bfloat16)
        q_i8, q_scale = quant_torch(state_work)
        state_i8[slot, :, :] = q_i8
        scale[slot, :, :] = q_scale.to(scale.dtype)
    torch.npu.synchronize()
    return out, state_i8, scale


# ---------------------------------------------------------------------------
# the gate
# ---------------------------------------------------------------------------


def _steps() -> int:
    raw = os.getenv(FULL_STEPS_ENV, str(DEFAULT_STEPS))
    steps = int(raw)
    assert steps > 0, f"{FULL_STEPS_ENV} must be positive"
    return steps


def test_gdn_state_quant_drift():
    steps = _steps()
    q, k, v, beta, g, indices, asl, state_i8, scale = build_stream(steps)

    checkpoints = {}
    for name in ("fused", "cycle"):
        runner = run_fused_chain if name == "fused" else run_cycle_chain
        # run 1: determinism baseline
        out1, state1, scale1 = runner(q, k, v, beta, g, indices, asl, state_i8, scale)
        # run 2: collect checkpoints while re-proving determinism
        collected = []

        def record(step, out_row, state, sc, sink=collected):
            sink.append((step, out_row.clone(), state.clone(), sc.clone()))

        out2, state2, scale2 = runner(q, k, v, beta, g, indices, asl, state_i8, scale, on_checkpoint=record)
        assert pool_digest(state1, scale1) == pool_digest(state2, scale2), f"{name} chain not deterministic"
        assert torch.equal(out1, out2), f"{name} outputs not deterministic"
        checkpoints[name] = collected

    # fused vs cycle at every checkpoint
    for (f_step, f_row, f_state, f_scale), (c_step, c_row, c_state, c_scale) in zip(
        checkpoints["fused"], checkpoints["cycle"]
    ):
        assert f_step == c_step
        q_err = state_int8_maxabsdiff(f_state, c_state)
        assert q_err <= 2, f"state drift {q_err} quanta at step {f_step}"
        row_err = rel_err(f_row, c_row)
        assert row_err <= REL_ERR_LIMIT, f"out rel-err {row_err} at step {f_step}"

    # short pure-torch reference over the first steps: same thresholds (the
    # reference chain mutates its pool copy, so hand it clones; the fused and
    # cycle chains start from the same pristine pools)
    tq, tk, tv, tb, tg = (
        q[:_TORCH_REF_STEPS],
        k[:_TORCH_REF_STEPS],
        v[:_TORCH_REF_STEPS],
        beta[:_TORCH_REF_STEPS],
        g[:_TORCH_REF_STEPS],
    )
    r_out, r_state, r_scale = run_torch_ref_chain(tq, tk, tv, tb, tg, indices, asl, state_i8.clone(), scale.clone())
    f_out_r, f_state_r, f_scale_r = run_fused_chain(tq, tk, tv, tb, tg, indices, asl, state_i8, scale)
    c_out_r, c_state_r, c_scale_r = run_cycle_chain(tq, tk, tv, tb, tg, indices, asl, state_i8, scale)
    assert state_int8_maxabsdiff(f_state_r, r_state) <= 2
    assert rel_err(f_scale_r, r_scale) <= REL_ERR_LIMIT
    assert rel_err(f_out_r, r_out) <= REL_ERR_LIMIT
    assert state_int8_maxabsdiff(c_state_r, r_state) <= 2
    assert rel_err(c_scale_r, r_scale) <= REL_ERR_LIMIT
    assert rel_err(c_out_r, r_out) <= REL_ERR_LIMIT
