# SPDX-License-Identifier: Apache-2.0 AND MIT
# Portions of the chunk algebra/triangular solve follow Tile-AI's MIT-licensed
# examples/linear_attention_and_rnn/opt_gdn at 7cd56930610e5b4f5cf426bf6c58e1cd0f3b9513.
"""Compiler-only definitions. This module is never imported by a serving worker.

All cross Cube/Vector transfers are explicit GM buffers. Inputs may be strided;
their physical spans and element strides are passed as bounded int32 scalars.
No auto-allocated outputs/workspaces, logarithm of beta or runtime JIT adapter.
"""

import tilelang.language as T
from tilelang import tvm

from .specification import Specification

CHUNK = 64
DIM = 128
L2_EPS = 1e-6


def recurrent(
    hv: int,
    max_chunks: int,
    max_sequences: int,
    max_tokens: int,
    state_dtype: str,
    fused: bool,
    post_norm: bool = True,
    key_heads: int = 8,
    activation: str = "sigmoid",
):
    """H or persistent H/O. State/H are V-first; no H-axis transpose exists."""
    ratio = Specification(key_heads=key_heads, value_heads=hv, activation=activation).ratio
    nc = tvm.tir.Var("nc", "int32")
    nseq = tvm.tir.Var("nseq", "int32")
    max_chunks = nc
    nv_count = max_sequences if fused else max_chunks  # noqa: F841 - preserve validated TileLang allocation/lowering
    zspan = tvm.tir.Var("zspan", "int32")
    POST_NORM = post_norm
    scale = DIM**-0.5

    @T.prim_func
    def main(
        QP: T.Tensor((key_heads, max_chunks, 64, 128), "bfloat16"),
        KP: T.Tensor((key_heads, max_chunks, 64, 128), "bfloat16"),
        U: T.Tensor((hv, max_chunks, 64, 128), "bfloat16"),
        W: T.Tensor((hv, max_chunks, 64, 128), "bfloat16"),
        GC: T.Tensor((hv, max_chunks, 64), "float32"),
        Desc: T.Tensor((nc, 3), "int32"),
        Off: T.Tensor((nseq + 1,), "int32"),
        S0: T.Tensor((nseq, hv, 128, 128), state_dtype),
        Z: T.Tensor((zspan,), "bfloat16"),
        Weight: T.Tensor((128,), "bfloat16"),
        MaskIncl: T.Tensor((64, 64), "float32"),
        NV: T.Tensor((24, 64, 128), "bfloat16"),
        Hist: T.Tensor((1 if fused else max_chunks, hv, 128, 128), "bfloat16"),
        O: T.Tensor((max_tokens, hv, 128), "bfloat16"),  # noqa: E741 - generated kernel ABI buffer name
        SHalf: T.Tensor((24, 128, 128), "bfloat16"),
        Proj: T.Tensor((24, 64, 128), "float32"),
        KDecay: T.Tensor((24, 64, 128), "bfloat16"),
        Delta: T.Tensor((24, 128, 128), "float32"),
        Inter: T.Tensor((24, 2, 64, 128), "float32"),
        QK: T.Tensor((24, 64, 64), "float32"),
        Coef: T.Tensor((24, 64, 64), "bfloat16"),
        Intra: T.Tensor((24, 64, 128), "float32"),
        SN: T.Tensor((nseq, hv, 128, 128), state_dtype),
        zt: T.int32,
        zh: T.int32,
    ):
        with T.Kernel(24, is_npu=True) as (owner, vid):
            state = T.alloc_ub((64, 128), "float32")
            delta = T.alloc_ub((64, 128), "float32")
            state_b = T.alloc_ub((64, 128), "bfloat16")
            u = T.alloc_ub((32, 128), "float32")
            p = T.alloc_ub((32, 128), "float32")
            ub = T.alloc_ub((32, 128), "bfloat16")
            k = p
            kb = T.alloc_ub((32, 128), "bfloat16")
            inter = u
            qk = T.alloc_ub((32, 64), "float32")
            coef = T.alloc_ub((32, 64), "bfloat16")
            gates = T.alloc_ub((64,), "float32")
            eg = T.alloc_ub((64,), "float32")
            grow = T.alloc_ub((32, 1), "float32")  # noqa: F841 - preserve validated TileLang allocation/lowering
            gcol = T.alloc_ub((1, 64), "float32")
            row_tmp = T.alloc_ub((256,), "float32")
            zf = T.alloc_ub((32, 128), "float32")
            wb = T.alloc_ub((128,), "bfloat16")
            wf = T.alloc_ub((1, 128), "float32")
            norm_work = T.decl_buffer((32, 128), "float32", data=delta.data)
            norm_row = T.alloc_ub((32,), "float32")
            norm_col = T.alloc_ub((32, 1), "float32")
            norm_original = T.alloc_ub((32,), "float32")
            norm_refine = T.alloc_ub((32,), "float32")
            z2 = T.decl_buffer((zspan, zt), "bfloat16", data=Z.data, strides=(zt, 1))
            mask_resident = T.alloc_ub((32, 64), "float32")
            gr2 = T.alloc_ub((32, 64), "float32")
            gc2 = T.alloc_ub((32, 64), "float32")  # noqa: F841 - preserve validated TileLang allocation/lowering
            sl = T.alloc_L1((128, 128), "bfloat16")
            wl = T.alloc_L1((64, 128), "bfloat16")
            kl = T.alloc_L1((64, 128), "bfloat16")
            vl = T.alloc_L1((64, 128), "bfloat16")
            ql = T.alloc_L1((64, 128), "bfloat16")
            kp_l1 = T.alloc_L1((64, 128), "bfloat16")
            al = T.alloc_L1((64, 64), "bfloat16")
            small = T.alloc_L0C((64, 128), "float32")
            large = T.alloc_L0C((128, 128), "float32")
            gram = T.alloc_L0C((64, 64), "float32")
            o2 = T.decl_buffer((max_tokens, hv * 128), "bfloat16", data=O.data)
            with T.Scope("V"):
                if fused:
                    T.copy(MaskIncl[vid * 32, 0], mask_resident)
                if POST_NORM:
                    T.copy(Weight, wb)
                    T.copy(wb, wf[0, :])
                for wave in T.serial(T.ceildiv(nseq * hv, 24)):
                    task = owner + wave * 24
                    if task < nseq * hv:
                        s = task // hv
                        h = task % hv
                        if state_dtype == "float32":
                            T.copy(S0[s, h, vid * 64, 0], state)
                        else:
                            T.copy(S0[s, h, vid * 64, 0], state_b)
                            T.copy(state_b, state)
                        if Off[s] < Off[s + 1]:
                            T.copy(state, state_b)
                            T.copy(state_b, SHalf[owner, vid * 64, 0])
                            T.set_cross_flag("MTE3", 0)
                        for c in T.serial(Off[s], Off[s + 1]):
                            vi = s if fused else c  # noqa: F841 - preserve validated TileLang allocation/lowering
                            T.copy(KP[h // ratio, c, vid * 32, 0], kb)
                            T.copy(U[h, c, vid * 32, 0], ub)
                            T.copy(GC[h, c, 0:64], gates)
                            T.copy(kb, k)
                            T.copy(ub, u)
                            T.tile.mul(eg, gates, -1.0)
                            T.tile.add(eg, eg, gates[63])
                            T.tile.exp(eg, eg)
                            T.tile.row_expand_mul_experiment(
                                k[:, 0:64], k[:, 0:64], eg[vid * 32 : vid * 32 + 32], tmp=row_tmp
                            )
                            T.tile.row_expand_mul_experiment(
                                k[:, 64:128], k[:, 64:128], eg[vid * 32 : vid * 32 + 32], tmp=row_tmp
                            )
                            T.copy(k, kb)
                            T.wait_cross_flag(1)
                            T.copy(Proj[owner, vid * 32, 0], p)
                            T.tile.sub(u, u, p)
                            T.copy(u, ub)
                            T.copy(ub, NV[owner, vid * 32, 0])
                            T.copy(kb, KDecay[owner, vid * 32, 0])
                            if fused:
                                T.wait_cross_flag(2)
                                T.copy(QK[owner, vid * 32, 0], qk)
                                T.copy(gates, gcol[0, :])
                                T.tile.broadcast(gr2, gcol)
                                T.tile.row_expand_sub_experiment(gr2, gr2, gates[vid * 32 : vid * 32 + 32], tmp=row_tmp)
                                T.tile.mul(gr2, gr2, -1.0)
                                T.tile.mul(gr2, gr2, mask_resident)
                                T.tile.exp(gr2, gr2)
                                T.tile.mul(qk, qk, gr2)
                                T.tile.mul(qk, qk, scale)
                                T.tile.mul(qk, qk, mask_resident)
                                T.copy(qk, coef)
                                T.copy(coef, Coef[owner, vid * 32, 0])
                            T.set_cross_flag("MTE3", 3)
                            if POST_NORM:
                                T.tile.fill(kb, 0)
                                if Desc[c, 2] == 64 and zt >= (hv - 1) * zh + 128:
                                    T.copy(z2[Desc[c, 1] + vid * 32, h * zh], kb)
                                else:
                                    for rr in T.serial(32):
                                        if vid * 32 + rr < Desc[c, 2]:
                                            token = Desc[c, 1] + vid * 32 + rr
                                            T.copy(Z[token * zt + h * zh : token * zt + h * zh + 128], kb[rr, :])
                                T.copy(kb, zf)
                            T.wait_cross_flag(5)
                            T.copy(Delta[owner, vid * 64, 0], delta)
                            T.tile.exp(eg, gates)
                            T.tile.mul(state, state, eg[63])
                            T.tile.add(state, state, delta)
                            if c + 1 < Off[s + 1]:
                                T.copy(state, state_b)
                                T.copy(state_b, SHalf[owner, vid * 64, 0])
                                T.set_cross_flag("MTE3", 0)
                            if fused:
                                T.wait_cross_flag(4)
                                T.copy(Inter[owner, c % 2, vid * 32, 0], inter)
                                T.copy(Intra[owner, vid * 32, 0], p)
                                T.tile.row_expand_mul_experiment(
                                    inter[:, 0:64], inter[:, 0:64], eg[vid * 32 : vid * 32 + 32], tmp=row_tmp
                                )
                                T.tile.row_expand_mul_experiment(
                                    inter[:, 64:128], inter[:, 64:128], eg[vid * 32 : vid * 32 + 32], tmp=row_tmp
                                )
                                T.tile.mul(inter, inter, scale)
                                T.tile.add(inter, inter, p)
                                T.copy(inter, ub)
                                if POST_NORM:
                                    T.copy(ub, inter)
                                    T.tile.mul(norm_work, inter, inter)
                                    T.reduce_sum(norm_work, norm_row, dim=1)
                                    T.tile.mul(norm_row, norm_row, 1.0 / 128)
                                    T.tile.add(norm_row, norm_row, 1e-6)
                                    T.copy(norm_row, norm_original)
                                    T.tile.rsqrt(norm_row, norm_row)
                                    T.tile.mul(norm_refine, norm_row, norm_row)
                                    T.tile.mul(norm_refine, norm_refine, norm_original)
                                    T.tile.mul(norm_refine, norm_refine, -0.5)
                                    T.tile.add(norm_refine, norm_refine, 1.5)
                                    T.tile.mul(norm_row, norm_row, norm_refine)
                                    T.copy(norm_row, norm_col[:, 0])
                                    T.tile.broadcast(norm_work, norm_col)
                                    T.tile.mul(inter, inter, norm_work)
                                    T.tile.broadcast(norm_work, wf)
                                    T.tile.mul(inter, inter, norm_work)
                                    T.tile.mul(norm_work, zf, -1.0)
                                    T.tile.exp(norm_work, norm_work)
                                    T.tile.add(norm_work, norm_work, 1.0)
                                    if activation == "sigmoid":
                                        T.tile.fill(zf, 1.0)
                                    T.tile.div(zf, zf, norm_work)
                                    T.tile.mul(inter, inter, zf)
                                    T.copy(inter, ub)
                                if Desc[c, 2] == 64:
                                    T.copy(ub, o2[Desc[c, 1] + vid * 32, h * 128])
                                else:
                                    for r in T.serial(32):
                                        if vid * 32 + r < Desc[c, 2]:
                                            T.copy(ub[r, :], O[Desc[c, 1] + vid * 32 + r, h, 0:128])

                        if state_dtype == "float32":
                            T.copy(state, SN[s, h, vid * 64, 0])
                        else:
                            T.copy(state, state_b)
                            T.copy(state_b, SN[s, h, vid * 64, 0])
            with T.Scope("C"):
                for wave in T.serial(T.ceildiv(nseq * hv, 24)):
                    task = owner + wave * 24
                    if task < nseq * hv:
                        s = task // hv
                        h = task % hv
                        if Off[s] < Off[s + 1]:
                            T.copy(W[h, Off[s], 0, 0], wl)
                            if fused:
                                T.copy(QP[h // ratio, Off[s], 0, 0], ql)
                                T.copy(KP[h // ratio, Off[s], 0, 0], kp_l1)
                        for c in T.serial(Off[s], Off[s + 1]):
                            vi = s if fused else c  # noqa: F841 - preserve validated TileLang allocation/lowering
                            T.wait_cross_flag(0)
                            T.copy(SHalf[owner, 0, 0], sl)
                            T.gemm_v0(wl, sl, small, transpose_B=True, init=True)
                            T.copy(small, Proj[owner, 0, 0])
                            T.set_cross_flag("FIX", 1)
                            if fused:
                                T.gemm_v0(ql, sl, small, transpose_B=True, init=True)
                                T.copy(small, Inter[owner, c % 2, 0, 0])
                                T.gemm_v0(ql, kp_l1, gram, transpose_B=True, init=True)
                                T.copy(gram, QK[owner, 0, 0])
                                T.set_cross_flag("FIX", 2)
                                # Q/W/K for c are no longer read after this point.
                                # Prefetch c+1 while Vector prepares the current
                                # NV/decay/coefficient. KDecay has its own kl.
                                if c + 1 < Off[s + 1]:
                                    T.copy(W[h, c + 1, 0, 0], wl)
                                    T.copy(QP[h // ratio, c + 1, 0, 0], ql)
                                    T.copy(KP[h // ratio, c + 1, 0, 0], kp_l1)
                            T.wait_cross_flag(3)
                            T.copy(NV[owner, 0, 0], vl)
                            T.copy(KDecay[owner, 0, 0], kl)
                            T.gemm_v0(vl, kl, large, transpose_A=True, init=True)
                            T.copy(large, Delta[owner, 0, 0])
                            T.set_cross_flag("FIX", 5)
                            if fused:
                                T.copy(Coef[owner, 0, 0], al)
                                T.gemm_v0(al, vl, small, init=True)
                                T.copy(small, Intra[owner, 0, 0])
                                T.set_cross_flag("FIX", 4)

    name = "fused_gdn_ho_norm" if POST_NORM else "fused_gdn_ho_core"
    return main.with_attr("global_symbol", name)
