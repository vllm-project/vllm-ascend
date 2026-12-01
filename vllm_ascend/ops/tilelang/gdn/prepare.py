# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions of the block solve derive from Tile-AI/tilelang-ascend opt_gdn
# at 7cd56930610e5b4f5cf426bf6c58e1cd0f3b9513. See LICENSE.tilelang.
"""A3 Prepare: FP32 block solve, Cube-owned assembly, BF16 coefficient to L1.

The leaf solve and both small GEMM inputs keep the original FP32 contract. Only
the assembled coefficient consumed by the final BF16 GEMMs is quantized.
"""

import tilelang.language as T
from tilelang import tvm


def prepare(hk, hv, max_chunks, beta_dtype):
    assert hv == 3 * hk and hk % 2 == 0
    qspan = tvm.tir.Var("qspan", "int32")
    kspan = tvm.tir.Var("kspan", "int32")
    vspan = tvm.tir.Var("vspan", "int32")
    gspan = tvm.tir.Var("gspan", "int32")
    bspan = tvm.tir.Var("bspan", "int32")
    nc = tvm.tir.Var("nc", "int32")
    bw = 16 if beta_dtype == "bfloat16" else 8
    max_chunks = nc

    @T.prim_func
    def main(
        Q: T.Tensor((qspan,), "bfloat16"),
        K: T.Tensor((kspan,), "bfloat16"),
        V: T.Tensor((vspan,), "bfloat16"),
        G: T.Tensor((gspan,), "float32"),
        B: T.Tensor((bspan,), beta_dtype),
        MaskStrict: T.Tensor((64, 64), "float32"),
        GateIndex: T.Tensor((64,), "uint32"),
        BetaIndex: T.Tensor((64,), "uint32"),
        Desc: T.Tensor((nc, 3), "int32"),
        QP: T.Tensor((hk, max_chunks, 64, 128), "bfloat16"),
        KP: T.Tensor((hk, max_chunks, 64, 128), "bfloat16"),
        U: T.Tensor((hv, max_chunks, 64, 128), "bfloat16"),
        W: T.Tensor((hv, max_chunks, 64, 128), "bfloat16"),
        GC: T.Tensor((hv, max_chunks, 64), "float32"),
        Gram: T.Tensor((24, 6, 64, 64), "float32"),
        Lower: T.Tensor((24, 6, 64, 64), "float32"),
        Inv: T.Tensor((24, 6, 64, 64), "float32"),
        CoefU: T.Tensor((24, 6, 64, 64), "bfloat16"),
        Cross: T.Tensor((24, 6, 32, 32), "float32"),
        L1Marker: T.Tensor((24, 32, 32), "bfloat16"),
        q_t: T.int32,
        q_h: T.int32,
        k_t: T.int32,
        k_h: T.int32,
        v_t: T.int32,
        v_h: T.int32,
        g_t: T.int32,
        g_h: T.int32,
        b_t: T.int32,
        b_h: T.int32,
    ):
        with T.Kernel(24, is_npu=True) as (block, vid):
            q2 = T.decl_buffer((qspan, q_t), "bfloat16", data=Q.data, strides=(q_t, 1))
            k2 = T.decl_buffer((kspan, k_t), "bfloat16", data=K.data, strides=(k_t, 1))
            v2 = T.decl_buffer((vspan, v_t), "bfloat16", data=V.data, strides=(v_t, 1))
            g2 = T.decl_buffer((gspan, g_t), "float32", data=G.data, strides=(g_t, 1))
            b2 = T.decl_buffer((bspan, b_t), beta_dtype, data=B.data, strides=(b_t, 1))
            qb = T.alloc_ub((32, 128), "bfloat16")
            kb = T.alloc_ub((32, 128), "bfloat16")
            vb = T.alloc_ub((32, 128), "bfloat16")
            qf = T.alloc_ub((32, 128), "float32")
            kf = T.alloc_ub((32, 128), "float32")
            norm_work = T.alloc_ub((32, 128), "float32")
            norm_row = T.alloc_ub((32,), "float32")
            norm_original = T.alloc_ub((32,), "float32")
            norm_refine = T.alloc_ub((32,), "float32")
            norm_col = T.alloc_ub((32, 1), "float32")  # noqa: F841 - preserve validated TileLang allocation/lowering
            gs = T.alloc_ub((64,), "float32")
            bs = T.alloc_ub((64,), "float32")
            prefix = T.alloc_ub((64,), "float32")
            bh = T.alloc_ub((64,), "bfloat16")
            gs_all = T.alloc_ub((3, 64), "float32")
            bs_all = T.alloc_ub((3, 64), "float32")
            gcol = T.alloc_ub((1, 64), "float32")
            gate_raw = T.alloc_ub((64, 8), "float32")
            beta_raw = T.alloc_ub((64, bw), beta_dtype)
            beta_fp = T.alloc_ub((64, bw), "float32")
            gate_idx = T.alloc_ub((64,), "uint32")
            beta_idx = T.alloc_ub((64,), "uint32")
            mask = T.alloc_ub((64, 64), "float32")
            gram_shared = T.alloc_ub((64, 64), "float32")
            gf = T.alloc_ub((64, 64), "float32")
            row_tmp = T.alloc_ub((512,), "float32")
            ah = T.alloc_ub((64, 64), "bfloat16")
            leaves = T.alloc_ub((192, 16), "float32")
            leaf_row = T.alloc_ub((192,), "float32")
            leaf_product = T.alloc_ub((192, 16), "float32")
            cross16 = T.alloc_ub((16, 16), "float32")  # noqa: F841 - preserve validated TileLang allocation/lowering
            cross32 = T.alloc_ub((32, 32), "float32")  # noqa: F841 - preserve validated TileLang allocation/lowering
            kl = T.alloc_L1((64, 128), "bfloat16")
            vl = T.alloc_L1((64, 128), "bfloat16")
            al = T.alloc_L1((64, 64), "bfloat16")
            pair_a = T.alloc_L1((32, 16), "float32")
            pair_b = T.alloc_L1((16, 32), "float32")
            d0 = T.alloc_L1((32, 32), "float32")
            d1 = T.alloc_L1((32, 32), "float32")
            low = T.alloc_L1((32, 32), "float32")
            mid = T.alloc_L1((32, 32), "float32")
            gram0 = T.alloc_L0C((64, 64), "float32")
            small16 = T.alloc_L0C((16, 16), "float32")  # noqa: F841 - preserve validated TileLang allocation/lowering
            small32 = T.alloc_L0C((32, 32), "float32")
            large0 = T.alloc_L0C((64, 128), "float32")
            with T.Scope("V"):
                T.copy(MaskStrict, mask)
                T.copy(GateIndex, gate_idx)
                T.copy(BetaIndex, beta_idx)
            for work in T.serial(T.ceildiv(nc * (hk // 2), 24)):
                cohort = block + work * 24
                if cohort < nc * (hk // 2):
                    c = cohort // (hk // 2)
                    kh = (cohort % (hk // 2)) * 2
                    hb = kh * 3
                    start = Desc[c, 1]
                    valid = Desc[c, 2]
                    with T.Scope("V"):
                        for half in T.serial(2):
                            T.tile.fill(qb, 0)
                            T.tile.fill(kb, 0)
                            if valid == 64 and q_t == 128 and k_t == 128 and q_h % 128 == 0 and k_h % 128 == 0:
                                T.copy(q2[start + half * 32 + (kh + vid) * (q_h // 128), 0], qb)
                                T.copy(k2[start + half * 32 + (kh + vid) * (k_h // 128), 0], kb)
                            elif valid == 64 and q_t >= (hk - 1) * q_h + 128 and k_t >= (hk - 1) * k_h + 128:
                                T.copy(q2[start + half * 32, (kh + vid) * q_h], qb)
                                T.copy(k2[start + half * 32, (kh + vid) * k_h], kb)
                            else:
                                for r in T.serial(32):
                                    if half * 32 + r < valid:
                                        t = start + half * 32 + r
                                        T.copy(
                                            Q[t * q_t + (kh + vid) * q_h : t * q_t + (kh + vid) * q_h + 128], qb[r, :]
                                        )
                                        T.copy(
                                            K[t * k_t + (kh + vid) * k_h : t * k_t + (kh + vid) * k_h + 128], kb[r, :]
                                        )
                            T.copy(qb, qf)
                            T.copy(kb, kf)
                            T.tile.mul(norm_work, qf, qf)
                            T.reduce_sum(norm_work, norm_row, dim=1)
                            T.tile.add(norm_row, norm_row, 1e-6)
                            T.copy(norm_row, norm_original)
                            T.tile.rsqrt(norm_row, norm_row)
                            T.tile.mul(norm_refine, norm_row, norm_row)
                            T.tile.mul(norm_refine, norm_refine, norm_original)
                            T.tile.mul(norm_refine, norm_refine, -0.5)
                            T.tile.add(norm_refine, norm_refine, 1.5)
                            T.tile.mul(norm_row, norm_row, norm_refine)
                            T.tile.row_expand_mul_experiment(qf[:, 0:64], qf[:, 0:64], norm_row, tmp=row_tmp[0:256])
                            T.tile.row_expand_mul_experiment(qf[:, 64:128], qf[:, 64:128], norm_row, tmp=row_tmp[0:256])
                            T.copy(qf, qb)
                            T.tile.mul(norm_work, kf, kf)
                            T.reduce_sum(norm_work, norm_row, dim=1)
                            T.tile.add(norm_row, norm_row, 1e-6)
                            T.copy(norm_row, norm_original)
                            T.tile.rsqrt(norm_row, norm_row)
                            T.tile.mul(norm_refine, norm_row, norm_row)
                            T.tile.mul(norm_refine, norm_refine, norm_original)
                            T.tile.mul(norm_refine, norm_refine, -0.5)
                            T.tile.add(norm_refine, norm_refine, 1.5)
                            T.tile.mul(norm_row, norm_row, norm_refine)
                            T.tile.row_expand_mul_experiment(kf[:, 0:64], kf[:, 0:64], norm_row, tmp=row_tmp[0:256])
                            T.tile.row_expand_mul_experiment(kf[:, 64:128], kf[:, 64:128], norm_row, tmp=row_tmp[0:256])
                            T.copy(kf, kb)
                            T.copy(qb, QP[kh + vid, c, half * 32, 0])
                            T.copy(kb, KP[kh + vid, c, half * 32, 0])
                        T.set_cross_flag("MTE3", 0)
                        # Group-contiguous G/B: one padded DMA and one three-head
                        # prefix scan, overlapped with Cube's two shared KKT GEMMs.
                        if g_h == 1 and b_h == 1:
                            T.tile.fill(gate_raw, 0)
                            T.tile.fill(beta_raw, 0)
                            if valid == 64:
                                T.copy(g2[start : start + 64, hb + vid * 3 : hb + vid * 3 + 3], gate_raw[:, 0:3])
                                T.copy(b2[start : start + 64, hb + vid * 3 : hb + vid * 3 + 3], beta_raw[:, 0:3])
                            else:
                                for row in T.serial(64):
                                    if row < valid:
                                        T.copy(
                                            G[
                                                (start + row) * g_t + hb + vid * 3 : (start + row) * g_t
                                                + hb
                                                + vid * 3
                                                + 3
                                            ],
                                            gate_raw[row, 0:3],
                                        )
                                        T.copy(
                                            B[
                                                (start + row) * b_t + hb + vid * 3 : (start + row) * b_t
                                                + hb
                                                + vid * 3
                                                + 3
                                            ],
                                            beta_raw[row, 0:3],
                                        )
                            T.copy(beta_raw, beta_fp)
                            T.tile.abs_experiment(gate_raw, gate_raw, 512)
                        T.wait_cross_flag(1)
                        T.copy(Gram[block, (hb + vid * 3) - hb, 0, 0], gram_shared)
                        T.tile.fill(leaves, 0)
                        for lane in T.serial(3):
                            local_head = vid * 3 + lane
                            if local_head < 6:
                                h = hb + local_head
                                if g_h == 1 and b_h == 1:
                                    T.tile.gather(gs, gate_raw, gate_idx, lane * 4)
                                    T.tile.gather(bs, beta_fp, beta_idx, lane * 4)
                                    T.copy(bs, bh)
                                    T.copy(bh, bs)
                                else:
                                    T.tile.fill(beta_raw, 0)
                                    T.tile.fill(gate_raw, 0)
                                    if valid == 64 and b_t >= (hv - 1) * b_h + 1 and g_t >= (hv - 1) * g_h + 1:
                                        T.copy(b2[start : start + 64, h * b_h : h * b_h + 1], beta_raw[:, 0:1])
                                        T.copy(g2[start : start + 64, h * g_h : h * g_h + 1], gate_raw[:, 0:1])
                                    else:
                                        for r in T.serial(64):
                                            if r < valid:
                                                bi = (start + r) * b_t + h * b_h
                                                gi = (start + r) * g_t + h * g_h
                                                T.copy(B[bi : bi + 1], beta_raw[r, 0:1])
                                                T.copy(G[gi : gi + 1], gate_raw[r, 0:1])
                                    T.tile.gather(gs, gate_raw, gate_idx, 0)
                                    T.copy(beta_raw, beta_fp)
                                    T.tile.gather(bs, beta_fp, beta_idx, 0)
                                    T.copy(bs, bh)
                                    T.copy(bh, bs)
                                    T.copy(gs, gcol[0, :])
                                    T.tile.broadcast(gf, gcol)
                                    T.tile.mul(gf, gf, mask)
                                    T.reduce_sum(gf, prefix, dim=1)
                                    T.tile.add(gs, prefix, gs)
                                T.copy(gs, gs_all[lane, 0:64])
                                T.copy(bs, bs_all[lane, 0:64])
                                T.copy(gs, GC[h, c, 0:64])
                                T.copy(gs, gcol[0, :])
                                T.tile.broadcast(gf, gcol)
                                T.tile.row_expand_sub_experiment(gf, gf, gs, tmp=row_tmp)
                                T.tile.mul(gf, gf, -1.0)
                                T.tile.mul(gf, gf, mask)
                                T.tile.exp(gf, gf)
                                T.tile.row_expand_mul_experiment(gf, gf, bs, tmp=row_tmp)
                                T.tile.mul(gf, gf, mask)
                                T.tile.mul(gf, gf, gram_shared)
                                T.copy(gf, ah)
                                T.copy(ah, gf)
                                for leaf in T.serial(4):
                                    T.copy(
                                        gf[leaf * 16 : leaf * 16 + 16, leaf * 16 : leaf * 16 + 16],
                                        leaves[(lane * 4 + leaf) * 16 : (lane * 4 + leaf) * 16 + 16, :],
                                    )
                                # Leaf diagonal blocks above remain positive.
                                # The Cube only reads off-diagonal Lower blocks:
                                # D1 @ (-L10) @ D0 removes two Vector negation trips.
                                T.tile.mul(gf, gf, -1.0)
                                T.copy(gf, Lower[block, (h) - hb, 0, 0])
                        T.tile.fill(leaf_row, 0)
                        T.tile.fill(leaf_product, 0)
                        T.tile.abs_experiment(leaves, leaves, 3072)
                        for lane in T.serial(3):
                            local_head = vid * 3 + lane
                            if local_head < 6:
                                h = hb + local_head
                                T.tile.fill(gf, 0)
                                for leaf in T.serial(4):
                                    T.copy(
                                        leaves[(lane * 4 + leaf) * 16 : (lane * 4 + leaf) * 16 + 16, :],
                                        gf[leaf * 16 : leaf * 16 + 16, leaf * 16 : leaf * 16 + 16],
                                    )
                                T.copy(gf, Inv[block, (h) - hb, 0, 0])
                                T.copy(gf, ah)
                                T.copy(ah, CoefU[block, (h) - hb, 0, 0])
                                if lane == 1:
                                    T.set_cross_flag("MTE3", 2)
                        T.set_cross_flag("MTE3", 4)
                        # Keep normalized K in FP32 across this cohort's sibling heads.
                        T.copy(KP[kh + vid, c, 0, 0], kb)
                        T.copy(kb, norm_work)
                        T.copy(KP[kh + vid, c, 32, 0], kb)
                        T.copy(kb, kf)
                        for lane in T.serial(3):
                            local_head = vid * 3 + lane
                            if local_head < 6:
                                h = hb + local_head
                                T.copy(gs_all[lane, 0:64], gs)
                                T.copy(bs_all[lane, 0:64], bs)
                                T.tile.exp(gs, gs)
                                T.tile.mul(gs, gs, bs)
                                for half in T.serial(2):
                                    T.tile.fill(vb, 0)
                                    if valid == 64 and v_t == 128 and v_h % 128 == 0:
                                        T.copy(v2[start + half * 32 + h * (v_h // 128), 0], vb)
                                    elif valid == 64 and v_t >= (hv - 1) * v_h + 128:
                                        T.copy(v2[start + half * 32, h * v_h], vb)
                                    else:
                                        for r in T.serial(32):
                                            if half * 32 + r < valid:
                                                t = start + half * 32 + r
                                                T.copy(V[t * v_t + h * v_h : t * v_t + h * v_h + 128], vb[r, :])
                                    T.copy(vb, qf)
                                    T.tile.row_expand_mul_experiment(
                                        qf[:, 0:64], qf[:, 0:64], bs[half * 32 : half * 32 + 32], tmp=row_tmp[0:256]
                                    )
                                    T.tile.row_expand_mul_experiment(
                                        qf[:, 64:128], qf[:, 64:128], bs[half * 32 : half * 32 + 32], tmp=row_tmp[0:256]
                                    )
                                    T.copy(qf, vb)
                                    T.copy(vb, U[h, c, half * 32, 0])
                                    if half == 0:
                                        T.tile.row_expand_mul_experiment(
                                            qf[:, 0:64], norm_work[:, 0:64], gs[0:32], tmp=row_tmp[0:256]
                                        )
                                        T.tile.row_expand_mul_experiment(
                                            qf[:, 64:128], norm_work[:, 64:128], gs[0:32], tmp=row_tmp[0:256]
                                        )
                                    else:
                                        T.tile.row_expand_mul_experiment(
                                            qf[:, 0:64], kf[:, 0:64], gs[32:64], tmp=row_tmp[0:256]
                                        )
                                        T.tile.row_expand_mul_experiment(
                                            qf[:, 64:128], kf[:, 64:128], gs[32:64], tmp=row_tmp[0:256]
                                        )
                                    T.copy(qf, kb)
                                    T.copy(kb, W[h, c, half * 32, 0])
                                if lane == 1:
                                    T.set_cross_flag("MTE3", 3)
                        T.set_cross_flag("MTE3", 5)
                    with T.Scope("C"):
                        T.wait_cross_flag(0)
                        for pair in T.serial(2):
                            T.copy(KP[kh + pair, c, 0, 0], kl)
                            T.gemm_v0(kl, kl, gram0, transpose_B=True, init=True)
                            T.copy(gram0, Gram[block, (hb + pair * 3) - hb, 0, 0])
                        T.set_cross_flag("FIX", 1)
                        T.wait_cross_flag(2)
                        # Pair both 16x16 diagonal products in one 32x16x32 GEMM.
                        # Only the diagonal output tiles are consumed. Do every
                        # first product before reading the results for pass two.
                        for sibling in T.serial(6):
                            h = hb + sibling
                            for half in T.serial(2):
                                T.copy(
                                    Inv[
                                        block,
                                        (h) - hb,
                                        half * 32 + 16 : half * 32 + 32,
                                        half * 32 + 16 : half * 32 + 32,
                                    ],
                                    pair_a[half * 16 : half * 16 + 16, :],
                                )
                                T.copy(
                                    Lower[block, (h) - hb, half * 32 + 16 : half * 32 + 32, half * 32 : half * 32 + 16],
                                    pair_b[:, half * 16 : half * 16 + 16],
                                )
                            T.gemm_v0(pair_a, pair_b, small32, init=True)
                            T.copy(small32, Cross[block, (h) - hb, 0, 0])
                        for sibling in T.serial(6):
                            h = hb + sibling
                            for half in T.serial(2):
                                T.copy(
                                    Cross[block, (h) - hb, half * 16 : half * 16 + 16, half * 16 : half * 16 + 16],
                                    pair_a[half * 16 : half * 16 + 16, :],
                                )
                                T.copy(
                                    Inv[block, (h) - hb, half * 32 : half * 32 + 16, half * 32 : half * 32 + 16],
                                    pair_b[:, half * 16 : half * 16 + 16],
                                )
                            T.gemm_v0(pair_a, pair_b, small32, init=True)
                            # One explicit lowering assembles both 16x16 tiles
                            # with ndNum=2, preserving FP32 Inv and BF16 CoefU.
                            T.copy(small32, Inv[block, (h) - hb, 0, 0])
                        for sibling in T.serial(6):
                            h = hb + sibling
                            T.copy(Inv[block, (h) - hb, 32, 32], d1)
                            T.copy(Lower[block, (h) - hb, 32, 0], low)
                            T.gemm_v0(d1, low, small32, init=True)
                            T.copy(small32, Cross[block, (h) - hb, 0, 0])
                        # Raw U/W are ready before final coefficient consumption.
                        T.wait_cross_flag(3)
                        for sibling in T.serial(6):
                            h = hb + sibling
                            # Load the seed coefficient before the FP32 operands.
                            # The extension also explicitly orders MTE2 -> FIX.
                            T.copy(CoefU[block, (h) - hb, 0, 0], al)
                            T.copy(Cross[block, (h) - hb, 0, 0], mid)
                            T.copy(Inv[block, (h) - hb, 0, 0], d0)
                            T.gemm_v0(mid, d0, small32, init=True)
                            # Exact lowering site: store becomes F322BF16 L0C ->
                            # the lower-left 32x32 tile of the NZ 64x64 L1 al.
                            T.copy(small32, L1Marker[block, 0, 0])
                            T.copy(U[h, c, 0, 0], vl)
                            T.gemm_v0(al, vl, large0, init=True)
                            T.copy(large0, U[h, c, 0, 0])
                            T.copy(W[h, c, 0, 0], kl)
                            T.gemm_v0(al, kl, large0, init=True)
                            T.copy(large0, W[h, c, 0, 0])

    return (
        main.with_attr("global_symbol", "fused_gdn_prepare")
        .with_attr("gdn_solve16_pair", 12)
        .with_attr("gdn_prefix3", 1)
        .with_attr("gdn_coef_coef_l1", 1)
        .with_attr("gdn_prefetch_cube_schedule", 1)
    )
