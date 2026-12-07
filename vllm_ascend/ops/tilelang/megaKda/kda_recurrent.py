# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contiguous-window KDA verify schedules for BF16 speculative requests on Ascend 950."""

import tilelang.ascend.language as T


def bind_recurrent(compute, B, L, H, D, *, paged, records_by_request, conv_group=None):
    """Define the standalone and request-ordered TileLang signatures."""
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
