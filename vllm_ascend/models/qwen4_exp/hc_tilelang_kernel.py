# mypy: disable-error-code="valid-type"
"""TileLang@Ascend fused HyperConnection combine + mix kernel for Qwen4Exp.

Single manual-scheduled mixed kernel (28 AIC + 56 AIV) implementing:
  1. combine_final: combined = bf16(residual + block * injection)
  2. grouped Gemma RMSNorm over hc=4 groups of width H (gamma fp32)
  3. merged down/gate projection via Cube:
       normed @ WDown.T -> silu(x / 4)             -> act    [M, L]
       normed @ WGate.T -> 2 * sigmoid(x / 4)      -> inject [M, 4]
  4. up projection + gated mean across 4 streams:
       act @ WUp.T -> sigmoid -> * normed -> mean / 4 -> mixed [M, H]

The kernel is specialized per row bucket BM in {16, 32, 64, 128, 256}:
row-bucket workspaces Normed [BM, D] and Act [BM, L] are static so the inner
GEMM loops need no per-chunk OOB fill; valid output rows are clipped by the
dynamic `rows` dimension of the user tensors. All 21/17 down-gate tiles and
20/16 up tiles fit in one wave over 28 blocks (except up for BM=256/BN_H=64
which uses 40 tiles and a two-wave loop).

Manual sync mirrors CANN TextGatedResidual A5 small-M protocol:
  * AIV-only global barrier (hardware SyncAll<true>, inter flag 14).
  * Intra-block AIC<->AIV flags in the 8..13 range (paired AIV0/AIV1 map to
    AIC base and base+16).
  * Down/gate acts and up gates move through L0C -> UB via T.dual_copy; AIV
    epilogues run in PIPE_V between pipe barriers.
"""

from functools import cache

# Geometries: (D = hc*H, H, L, hc)
Q38_GEOM = (10240, 2560, 320, 4)
Q4_GEOM = (8192, 2048, 256, 4)

GEOMETRIES = {
    "qwen38": Q38_GEOM,
    "qwen4": Q4_GEOM,
}

# Per row-bucket tiling: BM -> (BK, BN_H)
BUCKET_TILES = {
    16: (1024, 128),
    32: (1024, 128),
    64: (1024, 128),
    128: (512, 128),
    256: (256, 64),
}
BUCKETS = (16, 32, 64, 128, 256)
NUM_BLOCKS = 28

# Cross-core sync IDs on dav-3510 (CANN reserves 11..14 for hardware SyncAll;
# intra-block AIC/AIV ids use 8..13 for our protocol).
_FLAG_V0_DONE = 8  # AIV -> AIC: combine+norm written to GM
_FLAG_C0_READY = 9  # AIC -> AIV: down/gate tile landed in UB
_FLAG_C0_FREE = 10  # AIV -> AIC: UB free for next C0 tile
_FLAG_C1_GO = 11  # AIV -> AIC: act ready in GM (after AIV SyncAll)
_FLAG_C1_FREE = 12  # AIV -> AIC: g_ub free for next up channel
_FLAG_C1_READY = 13  # AIC -> AIV: up gate tile landed in UB
_FLAG_AIV_SYNC_ALL = 14  # hardware SyncAll<true> flag id


def _need_tilelang():
    import tilelang  # noqa: F401
    import tilelang.ascend.language as T  # noqa: F401
    from tilelang.ascend.language import simd as S  # noqa: F401

    return T, S


def build_prim_func(
    geometry: str,
    BM: int = 16,
    BN_H: int | None = None,
    BK: int | None = None,
    num_blocks: int = NUM_BLOCKS,
):
    """Construct the manual-scheduled fused HC kernel prim_func."""
    T, S = _need_tilelang()

    D, H, L, HC = GEOMETRIES[geometry]
    if BK is None or BN_H is None:
        default_bk, default_bnh = BUCKET_TILES[BM]
        BK = default_bk if BK is None else BK
        BN_H = default_bnh if BN_H is None else BN_H
    assert D == H * HC
    assert D % BK == 0 and L % 16 == 0 and H % BN_H == 0 and BM % 16 == 0
    ROWS = BM // 2
    NUM_KT = D // BK
    N_DOWN = L // 16
    N_TILES = N_DOWN + 1  # extra tile: gate (HC rows padded to 16)
    N_HID = H // BN_H
    VL = 64
    INV_H = 1.0 / float(H)
    INV_HC = 1.0 / float(HC)

    rows = T.dynamic("R")
    # Static padded workspace shapes: wrapper allocates [BM, D] and [BM, L]
    # zero-initialised; padding rows stay zero across calls.
    BM_D = BM
    BM_L = BM

    @T.prim_func
    def main(
        X: T.Tensor((rows, D), "bfloat16"),
        Block: T.Tensor((rows, H), "bfloat16"),
        InjIn: T.Tensor((rows, HC), "bfloat16"),
        WDown: T.Tensor((L, D), "bfloat16"),
        WUp: T.Tensor((D, L), "bfloat16"),
        WGate: T.Tensor((HC, D), "bfloat16"),
        Gamma: T.Tensor((D,), "float32"),
        Combined: T.Tensor((rows, D), "bfloat16"),
        Mixed: T.Tensor((rows, H), "bfloat16"),
        Inject: T.Tensor((rows, HC), "bfloat16"),
        Normed: T.Tensor((BM_D, D), "bfloat16"),
        Act: T.Tensor((BM_L, L), "bfloat16"),
        eps: T.float32,  # type: ignore[name-defined]
    ):
        with T.Kernel(num_blocks) as bx:
            # ---------------- UB / L1 / L0 allocations ----------------
            # V0 (combine + norm)
            v_x_ub = T.alloc_shared((H,), "bfloat16")
            v_b_ub = T.alloc_shared((H,), "bfloat16")
            v_g_ub = T.alloc_shared((H,), "float32")
            v_c_ub = T.alloc_shared((H,), "bfloat16")
            v_n_ub = T.alloc_shared((H,), "bfloat16")
            v_inj_ub = T.alloc_shared((16,), "bfloat16")

            # Cube L1/L0 (down/gate + up; phases share storage)
            x_l1 = T.alloc_l1((BM, BK), "bfloat16")
            w_l1 = T.alloc_l1((16, BK), "bfloat16")
            a_l1 = T.alloc_l1((BM, L), "bfloat16")
            wu_l1 = T.alloc_l1((BN_H, L), "bfloat16")
            c_l0c = T.alloc_l0c((BM, 16), "float32")
            g_l0c = T.alloc_l0c((BM, BN_H), "float32")

            # C0 epilogue UB
            c_ub = T.alloc_shared((ROWS, 16), "float32")
            out_c_ub = T.alloc_shared((ROWS, 16), "bfloat16")

            # C1 epilogue UB
            g_ub = T.alloc_shared((ROWS, BN_H), "float32")
            xu_ub = T.alloc_shared((ROWS, BN_H), "bfloat16")
            acc_ub = T.alloc_shared((ROWS, BN_H), "float32")
            out_u_ub = T.alloc_shared((ROWS, BN_H), "bfloat16")

            c_iters = (N_TILES + num_blocks - 1) // num_blocks
            u_iters = (N_HID + num_blocks - 1) // num_blocks
            v_total = rows * HC
            v_iters = (v_total + 2 * num_blocks - 1) // (2 * num_blocks)

            # =========================== CUBE ===========================
            with T.Cube():
                # Wait for AIV V0 (combine + norm) completion across all AIVs.
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_V0_DONE)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_V0_DONE + 16)

                # ---- C0: down + gate projections (N_TILES <= 21 < 28) ----
                for it in T.serial(c_iters):
                    tid = bx + it * num_blocks
                    if tid < N_TILES:
                        for kt in T.serial(NUM_KT):
                            T.copy(Normed[0:BM_D, kt * BK : (kt + 1) * BK], x_l1)
                            if tid < N_DOWN:
                                T.copy(WDown[tid * 16 : (tid + 1) * 16, kt * BK : (kt + 1) * BK], w_l1)
                            else:
                                T.copy(WGate[0:HC, kt * BK : (kt + 1) * BK], w_l1[0:HC, 0:BK])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.gemm(x_l1, w_l1, c_l0c, transpose_B=True, clear_accum=(kt == 0))
                            T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C0_FREE)
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C0_FREE + 16)
                        T.dual_copy(c_l0c, c_ub)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", _FLAG_C0_READY)
                        T.ascend_cross_core_set_flag(4, "PIPE_FIX", _FLAG_C0_READY + 16)

                # Drain the extra C0 free signal emitted by AIV before its loop.
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C0_FREE)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C0_FREE + 16)

                # Wait for AIV C0 epilogues + AIV SyncAll (act ready in GM).
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_GO)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_GO + 16)

                # ---- C1: up projection + gated mean ----
                for it in T.serial(u_iters):
                    tid = bx + it * num_blocks
                    if tid < N_HID:
                        h0 = tid * BN_H
                        T.copy(Act[0:BM_L, 0:L], a_l1)
                        for h in T.serial(HC):
                            T.copy(WUp[h * H + h0 : h * H + h0 + BN_H, 0:L], wu_l1)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.gemm(a_l1, wu_l1, g_l0c, transpose_B=True, clear_accum=True)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_FREE)
                            T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_FREE + 16)
                            T.dual_copy(g_l0c, g_ub)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", _FLAG_C1_READY)
                            T.ascend_cross_core_set_flag(4, "PIPE_FIX", _FLAG_C1_READY + 16)

                # Drain the extra C1 free signal emitted by AIV before its loop.
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_FREE)
                T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_FREE + 16)

            # =========================== VECTOR ===========================
            with T.Vector() as sid:
                # ---- V0: combine_final + grouped Gemma RMSNorm ----
                for it in T.serial(v_iters):
                    tid = bx * 2 + sid + it * (2 * num_blocks)
                    if tid < v_total:
                        row = tid // HC
                        head = tid % HC
                        T.copy(X[row, head * H : (head + 1) * H], v_x_ub)
                        T.copy(Block[row, 0:H], v_b_ub)
                        T.copy(Gamma[head * H : (head + 1) * H], v_g_ub)
                        T.copy(InjIn[row, head : head + 1], v_inj_ub[0:1])
                        T.ascend_pipe_barrier("PIPE_ALL")
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            inv = S.vdupv(
                                S.vcvt(S.vld(v_inj_ub[0], "UNPK_B16"), "float32", m32),
                                m32,
                            )
                            sq_acc = S.alloc_local((1,), "float32")
                            sq_acc[0] = S.vdup(T.float32(0.0), "float32", m32)
                            for c0 in range(0, H, VL):
                                xv = S.vcvt(S.vld(v_x_ub[c0], "UNPK_B16"), "float32", m32)
                                bv = S.vcvt(S.vld(v_b_ub[c0], "UNPK_B16"), "float32", m32)
                                cv = S.vadd(xv, S.vmul(bv, inv, m32), m32)
                                S.vsts(
                                    v_c_ub[c0],
                                    S.vcvt(cv, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                            S.mem_bar("VST_VLD")
                            for c0 in range(0, H, VL):
                                cv = S.vcvt(S.vld(v_c_ub[c0], "UNPK_B16"), "float32", m32)
                                S.vmula(sq_acc[0], cv, cv, m32)
                            sq = S.vcadd(sq_acc[0], m32)
                            one_v = S.vdup(T.float32(1.0), "float32", m32)
                            var_v = S.vadds(
                                S.vmuls(sq, T.float32(INV_H), m32),
                                eps,
                                m32,
                            )
                            rstd = S.vdupv(
                                S.vdiv(one_v, S.vsqrt(var_v, m32), m32),
                                m32,
                            )
                            for c0 in range(0, H, VL):
                                cv = S.vcvt(S.vld(v_c_ub[c0], "UNPK_B16"), "float32", m32)
                                gf = S.vld(v_g_ub[c0], "NORM")
                                nwf = S.vadd(gf, one_v, m32)
                                nv = S.vmul(S.vmul(cv, rstd, m32), nwf, m32)
                                S.vsts(
                                    v_n_ub[c0],
                                    S.vcvt(nv, "bfloat16", m32),
                                    m32,
                                    "PK_B32",
                                )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(v_c_ub, Combined[row, head * H : (head + 1) * H])
                        T.copy(v_n_ub, Normed[row, head * H : (head + 1) * H])
                        T.ascend_pipe_barrier("PIPE_ALL")

                # Global AIV barrier: all normed rows visible in GM.
                T.ascend_pipe_barrier("PIPE_ALL")
                T.ascend_sync_inter_arrive("PIPE_MTE3", _FLAG_AIV_SYNC_ALL)
                T.ascend_sync_inter_wait("PIPE_S", _FLAG_AIV_SYNC_ALL)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _FLAG_V0_DONE)

                # ---- C0 AIV epilogue (silu for down, 2*sigmoid for gate) ----
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _FLAG_C0_FREE)
                for it in T.serial(c_iters):
                    tid = bx + it * num_blocks
                    if tid < N_TILES:
                        T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C0_READY)
                        if tid < N_DOWN:
                            with T.SimdVF():
                                m16 = S.pset(32, "PAT_VL16")
                                one_v = S.vdup(T.float32(1.0), "float32", m16)
                                for r in range(ROWS):
                                    h = S.vld(c_ub[r, 0], "NORM")
                                    # Match CANN/Triton bf16 GEMM output rounding.
                                    h = S.vcvt(S.vcvt(h, "bfloat16", m16), "float32", m16)
                                    q = S.vmuls(h, T.float32(INV_HC), m16)
                                    nq = S.vmuls(h, T.float32(-INV_HC), m16)
                                    y = S.vdiv(
                                        q,
                                        S.vadd(one_v, S.vexp(nq, m16), m16),
                                        m16,
                                    )
                                    S.vsts(
                                        out_c_ub[r, 0],
                                        S.vcvt(y, "bfloat16", m16),
                                        m16,
                                        "PK_B32",
                                    )
                        else:
                            with T.SimdVF():
                                m16 = S.pset(32, "PAT_VL16")
                                one_v = S.vdup(T.float32(1.0), "float32", m16)
                                two_v = S.vdup(T.float32(2.0), "float32", m16)
                                for r in range(ROWS):
                                    h = S.vld(c_ub[r, 0], "NORM")
                                    h = S.vcvt(S.vcvt(h, "bfloat16", m16), "float32", m16)
                                    nq = S.vmuls(h, T.float32(-INV_HC), m16)
                                    y = S.vdiv(
                                        two_v,
                                        S.vadd(one_v, S.vexp(nq, m16), m16),
                                        m16,
                                    )
                                    S.vsts(
                                        out_c_ub[r, 0],
                                        S.vcvt(y, "bfloat16", m16),
                                        m16,
                                        "PK_B32",
                                    )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        if tid < N_DOWN:
                            T.copy(
                                out_c_ub,
                                Act[
                                    sid * ROWS : sid * ROWS + ROWS,
                                    tid * 16 : (tid + 1) * 16,
                                ],
                            )
                        else:
                            T.copy(
                                out_c_ub[0:ROWS, 0:HC],
                                Inject[sid * ROWS : sid * ROWS + ROWS, 0:HC],
                            )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _FLAG_C0_FREE)

                # Global AIV barrier: all act tiles written; release AIC C1.
                T.ascend_pipe_barrier("PIPE_ALL")
                T.ascend_sync_inter_arrive("PIPE_MTE3", _FLAG_AIV_SYNC_ALL)
                T.ascend_sync_inter_wait("PIPE_S", _FLAG_AIV_SYNC_ALL)
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _FLAG_C1_GO)

                # ---- C1 AIV epilogue: sigmoid(gate) * normed, mean over HC ----
                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", _FLAG_C1_FREE)
                for it in T.serial(u_iters):
                    tid = bx + it * num_blocks
                    if tid < N_HID:
                        h0 = tid * BN_H
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            z = S.vdup(T.float32(0.0), "float32", m32)
                            for r in range(ROWS):
                                for cc in range(0, BN_H, VL):
                                    S.vsts(acc_ub[r, cc], z, m32, "NORM_B32")
                        for h in T.serial(HC):
                            T.copy(
                                Normed[
                                    sid * ROWS : sid * ROWS + ROWS,
                                    h * H + h0 : h * H + h0 + BN_H,
                                ],
                                xu_ub,
                            )
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_cross_core_wait_flag(4, "PIPE_S", _FLAG_C1_READY)
                            with T.SimdVF():
                                m32 = S.pset(32, "PAT_ALL")
                                one_v = S.vdup(T.float32(1.0), "float32", m32)
                                for r in range(ROWS):
                                    for cc in range(0, BN_H, VL):
                                        gv = S.vld(g_ub[r, cc], "NORM")
                                        # Match CANN/Triton bf16 GEMM output rounding.
                                        gv = S.vcvt(S.vcvt(gv, "bfloat16", m32), "float32", m32)
                                        sig = S.vdiv(
                                            one_v,
                                            S.vadd(
                                                one_v,
                                                S.vexp(S.vmuls(gv, T.float32(-1.0), m32), m32),
                                                m32,
                                            ),
                                            m32,
                                        )
                                        xv = S.vcvt(
                                            S.vld(xu_ub[r, cc], "UNPK_B16"),
                                            "float32",
                                            m32,
                                        )
                                        av = S.vld(acc_ub[r, cc], "NORM")
                                        S.vsts(
                                            acc_ub[r, cc],
                                            S.vadd(av, S.vmul(xv, sig, m32), m32),
                                            m32,
                                            "NORM_B32",
                                        )
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.ascend_cross_core_set_flag(4, "PIPE_V", _FLAG_C1_FREE)
                        with T.SimdVF():
                            m32 = S.pset(32, "PAT_ALL")
                            for r in range(ROWS):
                                for cc in range(0, BN_H, VL):
                                    yv = S.vmuls(
                                        S.vld(acc_ub[r, cc], "NORM"),
                                        T.float32(INV_HC),
                                        m32,
                                    )
                                    S.vsts(
                                        out_u_ub[r, cc],
                                        S.vcvt(yv, "bfloat16", m32),
                                        m32,
                                        "PK_B32",
                                    )
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(
                            out_u_ub,
                            Mixed[
                                sid * ROWS : sid * ROWS + ROWS,
                                h0 : h0 + BN_H,
                            ],
                        )
                        T.ascend_pipe_barrier("PIPE_ALL")

    return main


@cache
def compile_kernel(
    geometry: str,
    BM: int = 16,
    BN_H: int | None = None,
    BK: int | None = None,
    num_blocks: int = NUM_BLOCKS,
    execution_backend: str = "tvm_ffi",
):
    """Compile (or hit cache for) the TileLang prim_func, CPU-only safe."""
    import tilelang

    prim = build_prim_func(geometry, BM=BM, BN_H=BN_H, BK=BK, num_blocks=num_blocks)
    pass_configs = {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    }
    return tilelang.compile(
        prim,
        target="ascend",
        execution_backend=execution_backend,
        pass_configs=pass_configs,
    )


def bucket_for_rows(rows: int) -> int:
    for b in BUCKETS:
        if rows <= b:
            return b
    raise ValueError(f"rows={rows} exceeds max bucket {BUCKETS[-1]}")
