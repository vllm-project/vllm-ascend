# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused TileLang convolution, recurrent verification and gated RMSNorm for GLM KDA."""

from functools import lru_cache
from types import SimpleNamespace

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.tilelang import HAS_TILELANG

_PACKED_INPUTS_KEY = "glm53_flash_fused_kda_inputs"
_MAX_BATCH = 10
_MAX_VERIFY_TOKENS = 8
WEIGHT_REUSE_BATCHES_BY_TOKENS = {2: range(3, 6), 5: range(2, 5)}


def bind_recurrent(compute, B, L, H, D, *, paged, records_by_request, conv_group=None):
    """Define the standalone and request-ordered TileLang signatures."""
    import tilelang.ascend.language as T

    pitch = 3 * H * D + H + 2 * D
    gate_shape = (B * L, H * D)
    cs_shape: tuple[object, ...]
    corr_shape: tuple[object, ...]
    kg_shape: tuple[object, ...]
    metadata_shape: tuple[object, ...]
    if paged:
        cs_shape = (T.dynamic("conv_blocks"), conv_group, D) if conv_group is not None else (T.dynamic("conv_rows"), D)
        state_shape = (T.dynamic("state_rows"), D)
        corr_shape = (T.dynamic("correction_rows"), D)
        kg_shape = (T.dynamic("kg_rows"), 2 * D)
        metadata_shape = (3, B)
    else:
        cs_shape = (B + 1, L + 2, 3 * H * D)
        state_shape = ((B + 1) * H * D, D)
        corr_shape = (B + 1, H, L, D)
        kg_shape = (B + 1, H, L, 2 * D)
        metadata_shape = (B,)
    commit_shape = (kg_shape[0], D)

    if records_by_request:

        @T.prim_func
        def main(
            P: T.Tensor((B * L, pitch), "bfloat16"),  # type: ignore[valid-type]
            FGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
            GGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
            CW: T.Tensor((H, 3, 4, D), "bfloat16"),  # type: ignore[valid-type]
            CS: T.Tensor(cs_shape, "bfloat16"),  # type: ignore[valid-type]
            State: T.Tensor(state_shape, "float32"),  # type: ignore[valid-type]
            Accepted: T.Tensor(metadata_shape, "int32"),  # type: ignore[valid-type]
            A: T.Tensor((H,), "float32"),  # type: ignore[valid-type]
            DT: T.Tensor((H, D), "float32"),  # type: ignore[valid-type]
            NW: T.Tensor((D,), "bfloat16"),  # type: ignore[valid-type]
            Y: T.Tensor((B * L, H * D), "bfloat16"),  # type: ignore[valid-type]
            Correction: T.Tensor(corr_shape, "float32"),  # type: ignore[valid-type]
            KG: T.Tensor(kg_shape, "bfloat16"),  # type: ignore[valid-type]
            CommitDecay: T.Tensor(commit_shape, "bfloat16"),  # type: ignore[valid-type]
            CommitKey: T.Tensor(commit_shape, "bfloat16"),  # type: ignore[valid-type]
        ):
            compute(P, FGate, GGate, CW, CS, State, Accepted, A, DT, NW, Y, Correction, KG, CommitDecay, CommitKey)

        return main

    @T.prim_func
    def main(
        P: T.Tensor((B * L, pitch), "bfloat16"),  # type: ignore[valid-type]
        FGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
        GGate: T.Tensor(gate_shape, "bfloat16"),  # type: ignore[valid-type]
        CW: T.Tensor((H, 3, 4, D), "bfloat16"),  # type: ignore[valid-type]
        CS: T.Tensor(cs_shape, "bfloat16"),  # type: ignore[valid-type]
        State: T.Tensor(state_shape, "float32"),  # type: ignore[valid-type]
        Accepted: T.Tensor(metadata_shape, "int32"),  # type: ignore[valid-type]
        A: T.Tensor((H,), "float32"),  # type: ignore[valid-type]
        DT: T.Tensor((H, D), "float32"),  # type: ignore[valid-type]
        NW: T.Tensor((D,), "bfloat16"),  # type: ignore[valid-type]
        Y: T.Tensor((B * L, H * D), "bfloat16"),  # type: ignore[valid-type]
        Correction: T.Tensor(corr_shape, "float32"),  # type: ignore[valid-type]
        KG: T.Tensor(kg_shape, "bfloat16"),  # type: ignore[valid-type]
    ):
        compute(P, FGate, GGate, CW, CS, State, Accepted, A, DT, NW, Y, Correction, KG, None, None)

    return main


def kda_verify_program(
    c,
    *,
    simd_convolution=False,
    reuse_weights=False,
    fast_math=False,
    precompute_keys=False,
    page_layout=None,
    strided_history=False,
):
    import tilelang.ascend.language as T

    # Use the hardware FP32 SFU on the measured verify schedules.
    six_token_shape = (c.tokens, c.hidden, c.heads, c.dim) == (6, 4096, 64, 128)
    sfu_precision = "ftz_true" if six_token_shape or fast_math else None
    direct_history = six_token_shape and c.batch == 1
    single_wave = c.batch == 1
    vector_checkpoint = getattr(c, "vector_checkpoint", False)
    records_by_request = getattr(c, "records_by_request", False)
    B, L, H, D = T.dynamic("B"), c.tokens, c.heads, c.dim
    # Both query and key rows are packed into the same Cube operand.
    state_rows = 16 if L <= 8 else 32

    # The standalone benchmark reserves row zero. Serving packs several cache fields
    # into a scheduler page and supplies distinct convolution and checkpoint IDs.
    paged = page_layout is not None
    if paged:
        conv_stride, conv_row, state_stride, corr_stride, kg_stride, corr_head_stride, kg_head_stride = page_layout
    else:
        conv_stride = conv_row = state_stride = corr_stride = kg_stride = 0
        corr_head_stride = kg_head_stride = L

    def jobs(core):
        if single_wave:
            return T.Unroll(1)
        return T.Pipelined(T.ceildiv(B * (H // 2) - core, 32), num_stages=3, annotations={"enable_offset": True})

    @T.macro
    def compute(P, FGate, GGate, CW, CS, State, Accepted, A, DT, NW, Y, Correction, KG, CommitDecay, CommitKey):
        with T.MixedKernel(32, sids=2) as (bx, sid):
            g0 = T.alloc_shared((L, D), "bfloat16")
            g1 = T.alloc_shared((L, D), "bfloat16")
            window = T.alloc_shared((3, L + 3, D), "bfloat16")
            cache = T.alloc_shared((3, L + 2, D), "bfloat16")
            cw = T.alloc_shared((3, 4, D), "bfloat16")
            conv = T.alloc_shared((3, L, D), "bfloat16")
            gate_weights = T.alloc_shared((L, D), "float32")
            if not simd_convolution:
                betaf = T.alloc_shared((L,), "float32")
            beta = T.alloc_shared((L, 1), "bfloat16")
            bs = T.alloc_shared((L,), "float32")
            ac = T.alloc_shared((1,), "int32")
            alog = T.alloc_shared((1,), "float32")
            dt = T.alloc_shared((D,), "float32")
            nw = T.alloc_shared((D,), "bfloat16")
            knq = T.alloc_shared((2, L, D), "float32")
            decay = T.alloc_shared((L, D), "float32")
            qk = T.alloc_shared((state_rows, D), "float32")
            if vector_checkpoint:
                state_ub = T.alloc_shared((D, D), "float32")
            else:
                qkl1 = T.alloc_l1((2 * state_rows, D), "float32")
                sl1 = T.alloc_l1((2 * D, D), "float32")
                cp = T.alloc_l0c((2 * state_rows, 2 * D), "float32")
            proj = T.alloc_shared((state_rows, 2 * D), "float32")
            if precompute_keys:
                adjk = T.alloc_shared((L, D), "float32")
            ck = T.alloc_shared((L, L), "float32")
            cq = T.alloc_shared((L, L), "float32")
            T.set_hf32_mode(None)
            corr = T.alloc_shared((L, D), "float32")
            kg = T.alloc_shared((L, 2 * D), "bfloat16")
            if paged and records_by_request:
                commit_values = T.alloc_shared((2, L, D), "bfloat16")
            y = T.alloc_shared((L, D), "bfloat16")
            T.copy(NW, nw)
            # Each core owns a fixed head pair across all batch items.
            if reuse_weights:
                owner = 2 * bx + sid
                T.copy(CW[owner, :, :, :], cw)
                T.copy(A[owner : owner + 1], alog)
                T.copy(DT[owner, :], dt)
            # Each Cube core owns one head pair in the single-wave case.
            for it in jobs(bx):
                job = it * 32 + bx
                b = it if reuse_weights else (0 if single_wave else job // (H // 2))
                hp = bx if single_wave or reuse_weights else job % (H // 2)
                h = hp * 2 + sid
                if vector_checkpoint:
                    first = Accepted[1, b] * state_stride + h * D
                    T.copy(State[first : first + D, :], state_ub)
                if not direct_history and not paged:
                    T.copy(Accepted[b : b + 1], ac)
                T.copy(FGate[b * L : (b + 1) * L, h * D : (h + 1) * D], g0)
                T.copy(GGate[b * L : (b + 1) * L, h * D : (h + 1) * D], g1)
                if not reuse_weights:
                    T.copy(CW[h, :, :, :], cw)
                    T.copy(A[h : h + 1], alog)
                    T.copy(DT[h, :], dt)
                T.copy(P[b * L : (b + 1) * L, 3 * H * D + h : 3 * H * D + h + 1], beta)
                for q in T.Serial(3):
                    T.copy(P[b * L : (b + 1) * L, (q * H + h) * D : (q * H + h + 1) * D], window[q, 3 : L + 3, :])
                    if strided_history:
                        offset = Accepted[0, b] * conv_stride + (Accepted[2, b] - 1) * conv_row + q * H + h
                        T.copy(CS[offset // conv_row : offset // conv_row + 3, offset % conv_row, :], window[q, :3, :])
                    elif paged:
                        for tap in T.Unroll(3):
                            offset = Accepted[0, b] * conv_stride + (Accepted[2, b] - 1 + tap) * conv_row + q * H + h
                            T.copy(CS[offset, :], window[q, tap, :])
                    elif direct_history:
                        # The accepted prefix selects three consecutive rows from the rollback cache.
                        start = Accepted[b] - 1
                        T.copy(CS[b + 1, start : start + 3, (q * H + h) * D : (q * H + h + 1) * D], window[q, :3, :])
                    else:
                        T.copy(CS[b + 1, :, (q * H + h) * D : (q * H + h + 1) * D], cache[q, :, :])
                if not direct_history and not paged:
                    with T.SimtVF(threads=128):
                        for q, t, j in T.Parallel(3, 3, D):
                            window[q, t, j] = cache[q, ac[0] - 1 + t, j]
                if simd_convolution:
                    with T.SimdVF():
                        one = T.simd.vdup(T.float32(1), "float32")
                        for q in T.Serial(3):
                            for j in T.Unroll(2):
                                kernels = T.simd.alloc_local((4,), "float32")
                                for tap in T.Unroll(4):
                                    kernels[tap] = T.simd.vcvt(
                                        T.simd.vld(cw[q, tap, j * 64], dist="UNPK_B16"), "float32"
                                    )
                                for t in T.Serial(L):
                                    cvreg = T.simd.alloc_local((1,), "float32")
                                    cvreg[0] = T.simd.vdup(T.float32(0), "float32")
                                    for tap in T.Unroll(4):
                                        x = T.simd.vcvt(
                                            T.simd.vld(window[q, t + tap, j * 64], dist="UNPK_B16"), "float32"
                                        )
                                        T.simd.vmula(cvreg[0], x, kernels[tap])
                                    x = T.simd.vcvt(
                                        T.simd.vdiv(
                                            cvreg[0],
                                            T.simd.vadd(
                                                one, T.simd.vexp(T.simd.vneg(cvreg[0]), precision=sfu_precision)
                                            ),
                                            precision=sfu_precision,
                                        ),
                                        "bfloat16",
                                    )
                                    T.simd.vsts(conv[q, t, j * 64], x, dist="PK_B32", extent=64)
                                    if q == 1:
                                        T.simd.vsts(kg[t, j * 64], x, dist="PK_B32", extent=64)
                else:
                    with T.SimtVF(threads=128):
                        cv = T.alloc_fragment((3, L, D), "float32")
                        for q, t, j in T.Parallel(3, L, D):
                            cv[q, t, j] = 0
                        for tap in T.Unroll(4):
                            for q, t, j in T.Parallel(3, L, D):
                                cv[q, t, j] += T.cast(window[q, t + tap, j], "float32") * T.cast(
                                    cw[q, tap, j], "float32"
                                )
                        for q, t, j in T.Parallel(3, L, D):
                            conv[q, t, j] = cv[q, t, j] / (1 + T.exp(-cv[q, t, j]))
                for q in T.Serial(3):
                    if strided_history:
                        offset = Accepted[0, b] * conv_stride + q * H + h
                        T.copy(
                            window[q, 1 : L + 3, :],
                            CS[offset // conv_row : offset // conv_row + L + 2, offset % conv_row, :],
                        )
                    elif paged:
                        for row in T.Unroll(L + 2):
                            offset = Accepted[0, b] * conv_stride + row * conv_row + q * H + h
                            T.copy(window[q, row + 1, :], CS[offset, :])
                    else:
                        T.copy(window[q, 1 : L + 3, :], CS[b + 1, :, (q * H + h) * D : (q * H + h + 1) * D])
                if not simd_convolution:
                    with T.SimtVF(threads=128):
                        for t, j in T.Parallel(L, D):
                            kg[t, j] = conv[1, t, j]
                            kg[t, D + j] = g0[t, j]
                        for t in T.Parallel(L):
                            betaf[t] = beta[t, 0]
                with T.SimdVF():
                    one = T.simd.vdup(T.float32(1), "float32")
                    zero = T.simd.vdup(T.float32(0), "float32")
                    scalar_mask = T.simd.pset(32, "PAT_VL1")
                    av = T.simd.vexp(T.simd.vld(alog[0], dist="BRC_B32"), precision=sfu_precision)
                    running = T.simd.alloc_local((2,), "float32")
                    running[0] = one
                    running[1] = one
                    if not vector_checkpoint:
                        for tail in T.Serial(state_rows - 2 * L):
                            T.simd.vsts(qk[2 * L + tail, 0], zero)
                            T.simd.vsts(qk[2 * L + tail, 64], zero)
                    for t in T.Serial(L):
                        for j in T.Unroll(2):
                            gate_input = T.simd.vcvt(T.simd.vld(g1[t, j * 64], dist="UNPK_B16"), "float32")
                            denominator = T.simd.vadd(
                                one, T.simd.vexp(T.simd.vneg(gate_input), precision=sfu_precision)
                            )
                            norm_weight = T.simd.vcvt(T.simd.vld(nw[j * 64], dist="UNPK_B16"), "float32")
                            weight = T.simd.vdiv(norm_weight, denominator, precision=sfu_precision)
                            T.simd.vsts(gate_weights[t, j * 64], weight)
                            if simd_convolution:
                                gate_bf = T.simd.vld(g0[t, j * 64], dist="UNPK_B16")
                                T.simd.vsts(kg[t, D + j * 64], gate_bf, dist="PK_B32")
                                gate_f = T.simd.vcvt(gate_bf, "float32")
                            else:
                                gate_f = T.simd.vcvt(T.simd.vld(g0[t, j * 64], dist="UNPK_B16"), "float32")
                            gg = T.simd.vadd(gate_f, T.simd.vld(dt[j * 64]))
                            den = T.simd.vadd(
                                one, T.simd.vexp(T.simd.vneg(T.simd.vmul(av, gg)), precision=sfu_precision)
                            )
                            gate = T.simd.vdiv(
                                T.simd.vdup(T.float32(c.lower_bound), "float32"), den, precision=sfu_precision
                            )
                            decay_value = T.simd.vexp(gate, precision=sfu_precision)
                            T.simd.vsts(decay[t, j * 64], decay_value)
                            running[j] = T.simd.vmul(running[j], decay_value)
                        for q in T.Serial(2):
                            c0 = T.simd.vcvt(T.simd.vld(conv[q, t, 0], dist="UNPK_B16"), "float32")
                            c1 = T.simd.vcvt(T.simd.vld(conv[q, t, 64], dist="UNPK_B16"), "float32")
                            ss = T.simd.vdupv(
                                T.simd.vadd(T.simd.vcadd(T.simd.vmul(c0, c0)), T.simd.vcadd(T.simd.vmul(c1, c1)))
                            )
                            safe = T.simd.vsel(ss, one, T.simd.vcmp(ss, zero, op="gt"))
                            inv = T.simd.vdiv(one, T.simd.vsqrt(safe, precision=sfu_precision), precision=sfu_precision)
                            scale = T.simd.vmuls(inv, T.if_then_else(q == 0, T.float32(D**-0.5), T.float32(1)))
                            T.simd.vsts(knq[q, t, 0], T.simd.vmul(c0, scale))
                            T.simd.vsts(knq[q, t, 64], T.simd.vmul(c1, scale))
                            if precompute_keys and q == 1:
                                T.simd.vsts(
                                    adjk[t, 0],
                                    T.simd.vdiv(T.simd.vmul(c0, scale), running[0], precision=sfu_precision),
                                )
                                T.simd.vsts(
                                    adjk[t, 64],
                                    T.simd.vdiv(T.simd.vmul(c1, scale), running[1], precision=sfu_precision),
                                )
                            T.simd.vsts(qk[(1 - q) * L + t, 0], T.simd.vmul(T.simd.vmul(c0, scale), running[0]))
                            T.simd.vsts(qk[(1 - q) * L + t, 64], T.simd.vmul(T.simd.vmul(c1, scale), running[1]))
                        if simd_convolution:
                            bv = T.simd.vcvt(T.simd.vld(beta[t, 0], dist="BRC_B16"), "float32")
                        else:
                            bv = T.simd.vld(betaf[t], dist="BRC_B32")
                        bb = T.simd.vdiv(
                            one,
                            T.simd.vadd(one, T.simd.vexp(T.simd.vneg(bv), precision=sfu_precision)),
                            precision=sfu_precision,
                        )
                        T.simd.vsts(bs[t], bb, scalar_mask, dist="ONEPT_B32", extent=1)
                if vector_checkpoint:
                    # Each timestep contributes a decay-weighted key and query vector.
                    with T.SimdVF():
                        first_lane = T.simd.pset(32, "PAT_VL1")
                        for t in T.Unroll(L):
                            k0 = T.simd.vld(qk[t, 0])
                            k1 = T.simd.vld(qk[t, 64])
                            q0 = T.simd.vld(qk[t + L, 0])
                            q1 = T.simd.vld(qk[t + L, 64])
                            for row in T.Serial(D):
                                s0 = T.simd.vld(state_ub[row, 0])
                                s1 = T.simd.vld(state_ub[row, 64])
                                sk = T.simd.vcadd(T.simd.vadd(T.simd.vmul(s0, k0), T.simd.vmul(s1, k1)))
                                sq = T.simd.vcadd(T.simd.vadd(T.simd.vmul(s0, q0), T.simd.vmul(s1, q1)))
                                T.simd.vsts(proj[t, sid * D + row], sk, first_lane, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(proj[t + L, sid * D + row], sq, first_lane, dist="ONEPT_B32", extent=1)
                else:
                    T.dual_copy(qk, qkl1)
                    if paged:
                        start_row = Accepted[1, b] * state_stride + hp * 2 * D
                        T.copy(State[start_row : start_row + 2 * D, :], sl1)
                    else:
                        T.copy(State[((b + 1) * H + hp * 2) * D : ((b + 1) * H + hp * 2 + 2) * D, :], sl1)
                    T.gemm(qkl1, sl1, cp, transpose_B=True, clear_accum=True)
                    T.dual_copy(cp, proj)
                with T.SimdVF():
                    one = T.simd.pset(32, "PAT_VL1")
                    ratio = T.simd.alloc_local((2,), "float32")
                    for t in T.Serial(L):
                        qt0 = T.simd.vld(knq[0, t, 0])
                        qt1 = T.simd.vld(knq[0, t, 64])
                        kt0 = T.simd.vld(knq[1, t, 0])
                        kt1 = T.simd.vld(knq[1, t, 64])
                        selfq = T.simd.vadd(T.simd.vcadd(T.simd.vmul(kt0, qt0)), T.simd.vcadd(T.simd.vmul(kt1, qt1)))
                        T.simd.vsts(cq[t, t], selfq, one, dist="ONEPT_B32", extent=1)
                        # qk holds Q and K multiplied by cumulative decay. Dividing each
                        # earlier K once replaces the backward decay scan for every query.
                        if precompute_keys:
                            kt0 = T.simd.vld(qk[t, 0])
                            kt1 = T.simd.vld(qk[t, 64])
                            qt0 = T.simd.vld(qk[t + L, 0])
                            qt1 = T.simd.vld(qk[t + L, 64])
                            for u in T.Serial(t):
                                k0 = T.simd.vld(adjk[u, 0])
                                k1 = T.simd.vld(adjk[u, 64])
                                kk = T.simd.vadd(T.simd.vcadd(T.simd.vmul(k0, kt0)), T.simd.vcadd(T.simd.vmul(k1, kt1)))
                                qq = T.simd.vadd(T.simd.vcadd(T.simd.vmul(k0, qt0)), T.simd.vcadd(T.simd.vmul(k1, qt1)))
                                T.simd.vsts(ck[t, u], kk, one, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(cq[t, u], qq, one, dist="ONEPT_B32", extent=1)
                        else:
                            ratio[0] = T.simd.vdup(T.float32(1), "float32")
                            ratio[1] = T.simd.vdup(T.float32(1), "float32")
                            for back in T.Serial(t):
                                u = t - 1 - back
                                ratio[0] = T.simd.vmul(ratio[0], T.simd.vld(decay[u + 1, 0]))
                                ratio[1] = T.simd.vmul(ratio[1], T.simd.vld(decay[u + 1, 64]))
                                k0 = T.simd.vmul(T.simd.vld(knq[1, u, 0]), ratio[0])
                                k1 = T.simd.vmul(T.simd.vld(knq[1, u, 64]), ratio[1])
                                kk = T.simd.vadd(T.simd.vcadd(T.simd.vmul(k0, kt0)), T.simd.vcadd(T.simd.vmul(k1, kt1)))
                                qq = T.simd.vadd(T.simd.vcadd(T.simd.vmul(k0, qt0)), T.simd.vcadd(T.simd.vmul(k1, qt1)))
                                T.simd.vsts(ck[t, u], kk, one, dist="ONEPT_B32", extent=1)
                                T.simd.vsts(cq[t, u], qq, one, dist="ONEPT_B32", extent=1)
                with T.SimdVF():
                    acc = T.simd.alloc_local((4,), "float32")
                    for t in T.Serial(L):
                        acc[0] = T.simd.vld(proj[t, sid * D])
                        acc[1] = T.simd.vld(proj[t, sid * D + 64])
                        acc[2] = T.simd.vld(proj[t + L, sid * D])
                        acc[3] = T.simd.vld(proj[t + L, sid * D + 64])
                        for u in T.Serial(t):
                            c0 = T.simd.vld(corr[u, 0])
                            c1 = T.simd.vld(corr[u, 64])
                            k = T.simd.vld(ck[t, u], dist="BRC_B32")
                            q = T.simd.vld(cq[t, u], dist="BRC_B32")
                            T.simd.vmula(acc[0], c0, k)
                            T.simd.vmula(acc[1], c1, k)
                            T.simd.vmula(acc[2], c0, q)
                            T.simd.vmula(acc[3], c1, q)
                        bet = T.simd.vld(bs[t], dist="BRC_B32")
                        c0 = T.simd.vmul(
                            T.simd.vsub(T.simd.vcvt(T.simd.vld(conv[2, t, 0], dist="UNPK_B16"), "float32"), acc[0]),
                            bet,
                        )
                        c1 = T.simd.vmul(
                            T.simd.vsub(T.simd.vcvt(T.simd.vld(conv[2, t, 64], dist="UNPK_B16"), "float32"), acc[1]),
                            bet,
                        )
                        T.simd.vsts(corr[t, 0], c0)
                        T.simd.vsts(corr[t, 64], c1)
                        selfq = T.simd.vld(cq[t, t], dist="BRC_B32")
                        out0 = T.simd.vadd(acc[2], T.simd.vmul(c0, selfq))
                        out1 = T.simd.vadd(acc[3], T.simd.vmul(c1, selfq))
                        # Match the BF16 core-output boundary before RMS normalization.
                        rr0 = T.simd.vcvt(T.simd.vcvt(out0, "bfloat16"), "float32")
                        rr1 = T.simd.vcvt(T.simd.vcvt(out1, "bfloat16"), "float32")
                        ss = T.simd.vdupv(
                            T.simd.vadd(T.simd.vcadd(T.simd.vmul(rr0, rr0)), T.simd.vcadd(T.simd.vmul(rr1, rr1)))
                        )
                        fp32_one = T.simd.vdup(T.float32(1), "float32")
                        inv = T.simd.vdiv(
                            fp32_one,
                            T.simd.vsqrt(
                                T.simd.vadds(T.simd.vmuls(ss, T.float32(1 / D)), T.float32(c.eps)),
                                precision=sfu_precision,
                            ),
                            precision=sfu_precision,
                        )
                        yy0 = T.simd.vmul(T.simd.vmul(rr0, inv), T.simd.vld(gate_weights[t, 0]))
                        yy1 = T.simd.vmul(T.simd.vmul(rr1, inv), T.simd.vld(gate_weights[t, 64]))
                        T.simd.vsts(y[t, 0], T.simd.vcvt(yy0, "bfloat16"), dist="PK_B32")
                        T.simd.vsts(y[t, 64], T.simd.vcvt(yy1, "bfloat16"), dist="PK_B32")
                        T.simd.mem_bar("VST_VLD")
                T.copy(y, Y[b * L : (b + 1) * L, h * D : (h + 1) * D])
                if paged:
                    record = b if records_by_request else Accepted[1, b]
                    cr = record * corr_stride + h * corr_head_stride
                    kr = record * kg_stride + h * kg_head_stride
                    T.copy(corr, Correction[cr : cr + L, :])
                    T.copy(kg, KG[kr : kr + L, :])
                    if records_by_request:
                        # Reuse the recurrence's FP32 values and round once at the commit-cache boundary.
                        with T.SimtVF(threads=128):
                            for t, j in T.Parallel(L, D):
                                commit_values[0, t, j] = decay[t, j]
                                commit_values[1, t, j] = knq[1, t, j]
                        T.copy(commit_values[0, :, :], CommitDecay[kr : kr + L, :])
                        T.copy(commit_values[1, :, :], CommitKey[kr : kr + L, :])
                else:
                    T.copy(corr, Correction[b + 1, h, :, :])
                    T.copy(kg, KG[b + 1, h, :, :])

    return bind_recurrent(
        compute,
        B,
        L,
        H,
        D,
        paged=paged,
        records_by_request=paged and records_by_request,
        conv_group=conv_row if strided_history else None,
    )


def _compile(program):
    import tilelang

    return tilelang.compile(program, target="ascend", execution_backend="tvm_ffi")


@lru_cache(maxsize=128)
def compile_verify(
    eps,
    lower_bound,
    layout,
    tokens,
    *,
    single_request,
    simd,
    vector_checkpoint,
    reuse_weights,
    records_by_request,
    strided_history=False,
):
    config = SimpleNamespace(
        eps=eps,
        lower_bound=lower_bound,
        batch=1 if single_request else 2,
        tokens=tokens,
        heads=64,
        hidden=4096,
        dim=128,
        vector_checkpoint=vector_checkpoint,
        records_by_request=records_by_request,
    )
    return _compile(
        kda_verify_program(
            config,
            page_layout=layout,
            simd_convolution=simd,
            fast_math=True,
            reuse_weights=reuse_weights,
            strided_history=strided_history,
        )
    )


class FusedKDAVerify:
    """Bind the convolution, recurrent verification and gated RMSNorm kernel.

    metadata contains conv page IDs, checkpoint page IDs, and accepted lengths.
    Each column describes one request. All requests in a call must have the
    same verification length T in [1, 16]. Prepare metadata with the scheduler.
    Request-ordered records include BF16 decay and normalized-key commit caches.
    """

    def __init__(self, layer, *, records_by_request=False):
        if records_by_request:
            conv, state = layer.kv_cache
            records = layer.recoverssm_records
            corr, kg = records.correction, records.key_gate
        else:
            conv, state, corr, kg = layer.kv_cache
        if layer._conv_state_dim_first:
            conv = conv.transpose(-1, -2)
        if (
            conv.ndim != 3
            or conv.shape[2] != 3 * 64 * 128
            or conv.stride(2) != 1
            or state.shape[1:] != (64, 128, 128)
            or corr.ndim != 4
            or corr.shape[1] != 64
            or corr.shape[3] != 128
            or kg.ndim != 4
            or kg.shape[1] != 64
            or kg.shape[3] != 256
            or any(not t.size(0) or not t[0].is_contiguous() for t in (state, corr, kg))
            or conv.dtype != torch.bfloat16
            or state.dtype != torch.float32
            or corr.dtype != torch.float32
            or kg.dtype != torch.bfloat16
        ):
            raise ValueError("Unsupported ReplaySSM page layout")
        strides = (conv.stride(0), conv.stride(1), state.stride(0), corr.stride(0), kg.stride(0))
        widths = (128, 128, 128, 128, 256)
        if any(stride % width for stride, width in zip(strides, widths)):
            raise ValueError("Cache strides must be multiples of the corresponding head width")
        # Record pages can be sized for a longer window than the current request.
        layout = tuple(stride // width for stride, width in zip(strides, widths)) + (corr.shape[2], kg.shape[2])
        self.tokens_capacity = min(conv.shape[1] - 2, corr.shape[2], kg.shape[2])
        self.tuned_a5 = self.supports_tuned_device(conv.device)
        self._records_by_request = records_by_request
        self._record_capacity = min(corr.shape[0], kg.shape[0])
        self.config = (layer.o_norm.eps, layer.kda_lower_bound, layout)

        def flat(t, width):
            size = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride()))
            if size % width:
                raise ValueError("Cache ends in an incomplete head row")
            return t.as_strided((size // width, width), (width, 1))

        if records_by_request:
            commit_caches = (records.decay_cache, records.normalized_key_cache)
            commit_shape = (*kg.shape[:-1], kg.size(-1) // 2)
            # Match the key/gate row numbering and use the same JIT shape parameter.
            if not kg.is_contiguous() or any(
                cache is None
                or cache.shape != commit_shape
                or cache.dtype != torch.bfloat16
                or cache.device != kg.device
                or not cache.is_contiguous()
                for cache in commit_caches
            ):
                raise ValueError("Unsupported ReplaySSM commit cache layout")
            self._commit_caches = tuple(flat(cache, commit_shape[-1]) for cache in commit_caches)

        if records_by_request:
            self.cw = layer._merged_conv_weight.view(4, 3, 64, 128).permute(2, 1, 0, 3).contiguous()
        else:
            self.cw = (
                torch.stack(
                    [m.weight.reshape(64, 128, 4) for m in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d)], dim=1
                )
                .permute(0, 1, 3, 2)
                .bfloat16()
                .contiguous()
            )
        self.a = layer.A_log.reshape(64).float().contiguous()
        self.dt = layer.dt_bias.reshape(64, 128).float().contiguous()
        self.nw = layer.o_norm.weight.reshape(128).bfloat16().contiguous()
        self.conv, self.state, self.corr, self.kg = [
            flat(t, w) for t, w in zip((conv, state, corr, kg), (128, 128, 128, 256))
        ]

    @staticmethod
    def supports_tuned_device(device):
        return device.type == "npu" and get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY)

    def __call__(self, projected, f_gate, g_gate, metadata, out):
        if projected.ndim != 2 or projected.shape[1] != 24896:
            raise ValueError("Expected merged QKV, beta, and low-rank gate projections with width 24896")
        rows = projected.shape[0]
        if any(t.shape != (rows, 8192) for t in (f_gate, g_gate, out)):
            raise ValueError("Expected projected gates and output with shape [rows, 8192]")
        if any(
            t.dtype != torch.bfloat16 or t.device != self.conv.device or not t.is_contiguous()
            for t in (projected, f_gate, g_gate, out)
        ):
            raise ValueError("Expected contiguous BF16 inputs and output on the bound cache device")
        if metadata.ndim != 2 or metadata.shape[0] != 3 or not metadata.shape[1]:
            raise ValueError("Expected three metadata fields per request")
        if metadata.dtype != torch.int32 or not metadata.is_contiguous() or metadata.device != projected.device:
            raise ValueError("Expected contiguous int32 metadata on the input device")
        batch = metadata.shape[1]
        tokens, remainder = divmod(rows, batch)
        if remainder or not 1 <= tokens <= min(16, self.tokens_capacity):
            raise ValueError("Expected 1–16 uniform tokens per request within the bound cache capacity")
        if self._records_by_request and batch > self._record_capacity:
            raise ValueError("Verification batch exceeds the request record capacity")
        tuned_six_token_batch = self.tuned_a5 and 7 <= batch <= 10 and tokens == 6
        small_long_window = 2 <= batch <= 10 and 9 <= tokens <= 11
        simd = batch >= 10 or tuned_six_token_batch or small_long_window

        # Each core can keep its convolution, decay and bias weights across requests.
        reuse_weights = self.tuned_a5 and batch in WEIGHT_REUSE_BATCHES_BY_TOKENS.get(tokens, ())
        conv = self.conv
        conv_row = self.config[2][1]
        # Group complete history rows so TileLang can transfer a head across several rows at once.
        strided_history = self.tuned_a5 and batch > 1 and conv_row > 0 and conv.shape[0] % conv_row == 0
        if strided_history:
            conv = conv.view(-1, conv_row, 128)
        middle = compile_verify(
            *self.config,
            tokens,
            single_request=batch == 1,
            simd=simd,
            vector_checkpoint=self.tuned_a5 and batch == 1 and tokens <= 4,
            reuse_weights=reuse_weights,
            records_by_request=self._records_by_request,
            strided_history=strided_history,
        )
        commit_caches = self._commit_caches if self._records_by_request else ()
        middle(
            projected,
            f_gate,
            g_gate,
            self.cw,
            conv,
            self.state,
            metadata,
            self.a,
            self.dt,
            self.nw,
            out,
            self.corr,
            self.kg,
            *commit_caches,
        )

        return out


def supports_fused_kda(layer, config: VllmConfig) -> bool:
    return (
        HAS_TILELANG
        and get_current_hardware_profile().supports(HardwareCapability.TILELANG_KDA_VERIFY)
        and layer.use_recoverssm
        and layer.tp_size == layer.pcp_size == 1
        and layer.projection_tp is None
        and (layer.hidden_size, layer.num_heads, layer.head_dim, layer.conv_size) == (4096, 64, 128, 4)
        and config.lora_config is None
    )


def try_fused_kda(
    layer,
    projected: torch.Tensor,
    f_gate: torch.Tensor,
    g_gate: torch.Tensor,
    out: torch.Tensor,
    metadata: GDNAttentionMetadata | None,
    context: ForwardContext,
) -> bool:
    if (
        context.cudagraph_runtime_mode != CUDAGraphMode.NONE
        or not isinstance(metadata, GDNAttentionMetadata)
        or metadata.num_prefills
        or metadata.num_decodes
        or not 1 <= metadata.num_spec_decodes <= _MAX_BATCH
        or metadata.num_actual_tokens != projected.shape[0]
        or projected.device.type != "npu"
        or layer._merged_conv_weight is None
        or torch.npu.is_current_stream_capturing()
    ):
        return False

    batch = metadata.num_spec_decodes
    tokens, remainder = divmod(metadata.num_actual_tokens, batch)
    if remainder or not 2 <= tokens <= min(layer.num_spec + 1, _MAX_VERIFY_TOKENS):
        return False
    records = layer.recoverssm_records
    assert records is not None
    decay_cache, normalized_key_cache = records.decay_cache, records.normalized_key_cache
    if decay_cache is None or normalized_key_cache is None:
        return False
    conv, state = layer.kv_cache
    history = conv.size(-1 if layer._conv_state_dim_first else -2)
    max_accepted = history - 2
    if (
        tokens > min(max_accepted, records.correction.size(2), records.key_gate.size(2))
        or batch > min(records.correction.size(0), records.key_gate.size(0))
        or not records.key_gate.is_contiguous()
        or not decay_cache.is_contiguous()
        or not normalized_key_cache.is_contiguous()
    ):
        return False
    rows = metadata.num_actual_tokens
    if (
        projected.shape != (rows, 24896)
        or f_gate.shape != (1, rows, 64, 128)
        or g_gate.shape != (rows, 64, 128)
        or out.shape != (1, rows, 64, 128)
        or any(
            t.dtype != torch.bfloat16 or t.device != conv.device or not t.is_contiguous()
            for t in (projected, f_gate, g_gate, out)
        )
    ):
        return False

    binding = layer._fused_kda_binding
    needs_binding = binding is None or binding[0] is not conv or binding[1] is not state or binding[2] is not records
    if needs_binding and not FusedKDAVerify.supports_tuned_device(projected.device):
        layer._enable_fused_kda = False
        return False

    cache_bounds = (conv.size(0), state.size(0), max_accepted)
    packed = _get_fused_kda_inputs(context, metadata, tokens, cache_bounds)
    if packed is None:
        return False

    if needs_binding:
        try:
            verify = FusedKDAVerify(layer, records_by_request=True)
        except ValueError as exc:
            logger.warning_once("GLM KDA TileLang cache binding rejected: %s", exc)
            layer._enable_fused_kda = False
            return False
        binding = layer._fused_kda_binding = (conv, state, records, verify)

    wait_for_kv_layer_from_connector(layer.prefix)
    binding[3](projected, f_gate.view(rows, -1), g_gate.view(rows, -1), packed, out.view(rows, -1))
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    return True


def _get_fused_kda_inputs(
    context: ForwardContext, metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    # ForwardContext is recreated for each step, even when metadata buffers are reused.
    cache = context.additional_kwargs.setdefault(_PACKED_INPUTS_KEY, {})
    key = (id(metadata), tokens, cache_bounds)
    if key not in cache:
        cache[key] = _prepare_fused_kda_inputs(metadata, tokens, cache_bounds)
    return cache[key]


def _prepare_fused_kda_inputs(
    metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    batch = metadata.num_spec_decodes
    indices = metadata.spec_state_indices_tensor
    spec = getattr(metadata, "spec_decode_metadata", None)
    if indices is None or spec is None:
        return None
    conv = spec.spec_causal_conv1d
    pages = conv.cache_indices
    if pages.ndim == 2:
        pages = pages[:, 0]
    positions = metadata.spec_query_start_loc
    if (
        positions is None
        or positions.numel() != batch + 1
        or indices.size(0) != batch
        or pages.numel() != batch
        or conv.num_accepted_tokens.numel() != batch
    ):
        return None
    checkpoint = indices[:, 0]
    accepted = conv.num_accepted_tokens
    max_conv, max_state, max_accepted = cache_bounds
    # Only real, uniform requests with allocated pages can enter this kernel.
    # Check once per cache group, whose metadata is shared across its layers.
    valid = (
        ((pages > 0) & (pages < max_conv)).all()
        & ((checkpoint > 0) & (checkpoint < max_state)).all()
        & ((accepted >= 1) & (accepted <= max_accepted)).all()
        & (positions[0] == 0)
        & ((positions[1:] - positions[:-1]) == tokens).all()
    )
    if not valid.item():
        return None
    return torch.stack((pages, checkpoint, accepted)).to(torch.int32)
