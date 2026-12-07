# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 Cube/Vector short-window Verify, adapted from vllm-ascend PR #24470.

FP32 checkpoint projections for the entire window execute on Cube. Two AIVs
prepare independent heads and solve their small correction recurrences while
Cube prefetches four checkpoints through an L1 ring. Two GM slots pipeline the
producer/consumer handoff; their storage belongs to the worker execution slot.
The public derived records retain their BF16 ABI.
"""

import tilelang.ascend.language as T

BETA_ALIGNMENT = 16  # BF16 MTE rows start on a 32-byte UB boundary.
VECTOR_LANES = 64
HEAD_DIM = 2 * VECTOR_LANES
GRAM_HALF_STRIDE = 32
DIAG_HALF_STRIDE = 8


@T.macro
def _pack_records(key, gate, packed, key_out, window, store_raw_gate):
    with T.SimdVF():
        mask = T.simd.pset(16)
        for token in T.unroll(window, explicit=True):
            key_reg = T.simd.vld(key[token, 0])
            if store_raw_gate:
                gate_reg = T.simd.vld(gate[token, 0])
                T.simd.vsts(packed[token, 0], key_reg, mask, dist="NORM_B16")
                T.simd.vsts(packed[token, HEAD_DIM], gate_reg, mask, dist="NORM_B16")
            else:
                T.simd.vsts(key_out[token, 0], key_reg, mask, dist="NORM_B16")


@T.macro
def _preprocess(args, q, k, q_hat, k_hat, raw_gate, bias, decay, probes, window, bounded):
    """Fuse normalization, gate/decay and Cube probes in vector registers."""
    neg_a = -args[0]
    lower = args[1]
    with T.SimdVF():
        mask = T.simd.pset(32)
        one_lane = T.simd.pset(32, "PAT_VL1")
        one = T.simd.vdup(1.0, "float32", one_lane)
        scale = T.simd.vdup(0.08838834764831845, "float32", one_lane)
        bias0 = T.simd.vld(bias[0, 0])
        bias1 = T.simd.vld(bias[0, VECTOR_LANES])
        cumulative = T.simd.alloc_local(2, "float32")
        for token in T.unroll(window, explicit=True):
            q0 = T.simd.vld(q[token, 0])
            q1 = T.simd.vld(q[token, VECTOR_LANES])
            k0 = T.simd.vld(k[token, 0])
            k1 = T.simd.vld(k[token, VECTOR_LANES])
            q_sq = T.simd.vadd(T.simd.vmul(q0, q0, mask), T.simd.vmul(q1, q1, mask), mask)
            k_sq = T.simd.vadd(T.simd.vmul(k0, k0, mask), T.simd.vmul(k1, k1, mask), mask)
            q_norm = T.simd.vcadd(q_sq, mask)
            k_norm = T.simd.vcadd(k_sq, mask)
            q_zero = T.simd.vcmps(q_norm, 0.0, one_lane, op="eq")
            k_zero = T.simd.vcmps(k_norm, 0.0, one_lane, op="eq")
            q_norm = T.simd.vsel(one, q_norm, q_zero)
            k_norm = T.simd.vsel(one, k_norm, k_zero)
            q_norm = T.simd.vsqrt(q_norm, one_lane, precision="ftz_true")
            k_norm = T.simd.vsqrt(k_norm, one_lane, precision="ftz_true")
            q_scale = T.simd.vdiv(scale, q_norm, one_lane, precision="ftz_true")
            k_scale = T.simd.vdiv(one, k_norm, one_lane, precision="ftz_true")
            q_scale = T.simd.vdupv(q_scale, mask)
            k_scale = T.simd.vdupv(k_scale, mask)
            q0 = T.simd.vmul(q0, q_scale, mask)
            q1 = T.simd.vmul(q1, q_scale, mask)
            k0 = T.simd.vmul(k0, k_scale, mask)
            k1 = T.simd.vmul(k1, k_scale, mask)
            T.simd.vsts(q_hat[token, 0], q0, mask)
            T.simd.vsts(q_hat[token, VECTOR_LANES], q1, mask)
            T.simd.vsts(k_hat[token, 0], k0, mask)
            T.simd.vsts(k_hat[token, VECTOR_LANES], k1, mask)
            g0 = T.simd.vadd(T.simd.vld(raw_gate[token, 0]), bias0, mask)
            g1 = T.simd.vadd(T.simd.vld(raw_gate[token, VECTOR_LANES]), bias1, mask)
            if bounded:
                lower_reg = T.simd.vdup(lower, "float32", mask)
                g0 = T.simd.vmuls(g0, neg_a, mask)
                g1 = T.simd.vmuls(g1, neg_a, mask)
                g0 = T.simd.vadds(T.simd.vexp(g0, mask, precision="ftz_true"), 1.0, mask)
                g1 = T.simd.vadds(T.simd.vexp(g1, mask, precision="ftz_true"), 1.0, mask)
                g0 = T.simd.vdiv(lower_reg, g0, mask, precision="ftz_true")
                g1 = T.simd.vdiv(lower_reg, g1, mask, precision="ftz_true")
            else:
                softplus0 = T.simd.vmuls(T.simd.vabs(g0, mask), -1.0, mask)
                softplus1 = T.simd.vmuls(T.simd.vabs(g1, mask), -1.0, mask)
                softplus0 = T.simd.vadds(T.simd.vexp(softplus0, mask, precision="ftz_true"), 1.0, mask)
                softplus1 = T.simd.vadds(T.simd.vexp(softplus1, mask, precision="ftz_true"), 1.0, mask)
                softplus0 = T.simd.vln(softplus0, mask, precision="ftz_true")
                softplus1 = T.simd.vln(softplus1, mask, precision="ftz_true")
                g0 = T.simd.vadd(T.simd.vmaxs(g0, 0.0, mask), softplus0, mask)
                g1 = T.simd.vadd(T.simd.vmaxs(g1, 0.0, mask), softplus1, mask)
                g0 = T.simd.vmuls(g0, neg_a, mask)
                g1 = T.simd.vmuls(g1, neg_a, mask)
            d0 = T.simd.vexp(g0, mask, precision="ftz_true")
            d1 = T.simd.vexp(g1, mask, precision="ftz_true")
            T.simd.vsts(decay[token, 0], d0, mask)
            T.simd.vsts(decay[token, VECTOR_LANES], d1, mask)
            if token == 0:
                cumulative[0] = d0
                cumulative[1] = d1
            else:
                cumulative[0] = T.simd.vmul(cumulative[0], d0, mask)
                cumulative[1] = T.simd.vmul(cumulative[1], d1, mask)
            pk0 = T.simd.vmul(k0, cumulative[0], mask)
            pk1 = T.simd.vmul(k1, cumulative[1], mask)
            pq0 = T.simd.vmul(q0, cumulative[0], mask)
            pq1 = T.simd.vmul(q1, cumulative[1], mask)
            T.simd.vsts(probes[token, 0], pk0, mask)
            T.simd.vsts(probes[token, VECTOR_LANES], pk1, mask)
            T.simd.vsts(probes[window + token, 0], pq0, mask)
            T.simd.vsts(probes[window + token, VECTOR_LANES], pq1, mask)


@T.macro
def _gram(decay, keys, queries, kk, qk, diagonal, window):
    """Keep step decays and normalized keys resident for triangular products."""
    for half in T.unroll(2, explicit=True):
        with T.SimdVF():
            mask = T.simd.pset(32)
            one_lane = T.simd.pset(32, "PAT_VL1")
            steps = T.simd.alloc_local(window - 1, "float32")
            key_regs = T.simd.alloc_local(window, "float32")
            product = T.simd.alloc_local(1, "float32")
            for token in T.unroll(1, window, explicit=True):
                steps[token - 1] = T.simd.vld(decay[token, half * VECTOR_LANES])
            for token in T.unroll(window, explicit=True):
                key_regs[token] = T.simd.vld(keys[token, half * VECTOR_LANES])
            for token in T.unroll(window, explicit=True):
                query = T.simd.vld(queries[token, half * VECTOR_LANES])
                self_qk = T.simd.vmul(query, key_regs[token], mask)
                self_qk = T.simd.vcadd(self_qk, mask)
                T.simd.vsts(diagonal[half * DIAG_HALF_STRIDE + token], self_qk, one_lane, dist="ONEPT_B32")
                if token > 0:
                    product[0] = steps[token - 1]
                    for backward in T.unroll(window - 1, explicit=True):
                        if backward < token:
                            previous = token - 1 - backward
                            pair = token * (token - 1) // 2 + previous
                            if backward > 0:
                                product[0] = T.simd.vmul(product[0], steps[previous], mask)
                            decayed_key = T.simd.vmul(key_regs[previous], product[0], mask)
                            key_key = T.simd.vmul(key_regs[token], decayed_key, mask)
                            query_key = T.simd.vmul(query, decayed_key, mask)
                            key_key = T.simd.vcadd(key_key, mask)
                            query_key = T.simd.vcadd(query_key, mask)
                            T.simd.vsts(kk[half * GRAM_HALF_STRIDE + pair], key_key, one_lane, dist="ONEPT_B32")
                            T.simd.vsts(qk[half * GRAM_HALF_STRIDE + pair], query_key, one_lane, dist="ONEPT_B32")


@T.macro
def _solve(kk, qk, diagonal, beta, values, projected, correction, output, window):
    """Solve each short triangular recurrence without spilling corrections."""
    for half in T.unroll(2, explicit=True):
        with T.SimdVF():
            mask = T.simd.pset(32)
            corrections = T.simd.alloc_local(window, "float32")
            result = T.simd.alloc_local(1, "float32")
            for token in T.unroll(window, explicit=True):
                value = T.simd.vld(values[token, half * VECTOR_LANES])
                projection = T.simd.vld(projected[token, half * VECTOR_LANES])
                corrections[token] = T.simd.vsub(value, projection, mask)
                for previous in T.unroll(window - 1, explicit=True):
                    if previous < token:
                        pair = token * (token - 1) // 2 + previous
                        coefficient = T.simd.vadd(
                            T.simd.vld(kk[pair], dist="BRC_B32"),
                            T.simd.vld(kk[GRAM_HALF_STRIDE + pair], dist="BRC_B32"),
                            mask,
                        )
                        coefficient = T.simd.vmuls(coefficient, -1.0, mask)
                        T.simd.vmula(corrections[token], corrections[previous], coefficient, mask)
                beta_reg = T.simd.vld(beta[token], dist="BRC_B32")
                corrections[token] = T.simd.vmul(corrections[token], beta_reg, mask)
                T.simd.vsts(correction[token, half * VECTOR_LANES], corrections[token], mask)
                result[0] = T.simd.vld(projected[window + token, half * VECTOR_LANES])
                for previous in T.unroll(window - 1, explicit=True):
                    if previous < token:
                        pair = token * (token - 1) // 2 + previous
                        coefficient = T.simd.vadd(
                            T.simd.vld(qk[pair], dist="BRC_B32"),
                            T.simd.vld(qk[GRAM_HALF_STRIDE + pair], dist="BRC_B32"),
                            mask,
                        )
                        T.simd.vmula(result[0], corrections[previous], coefficient, mask)
                coefficient = T.simd.vadd(
                    T.simd.vld(diagonal[token], dist="BRC_B32"),
                    T.simd.vld(diagonal[DIAG_HALF_STRIDE + token], dist="BRC_B32"),
                    mask,
                )
                T.simd.vmula(result[0], corrections[token], coefficient, mask)
                T.simd.vsts(output[token, half * VECTOR_LANES], result[0], mask)


@T.macro
def _cast(dst, src, count):
    dst_flat = T.reshape(dst, (count,))
    src_flat = T.reshape(src, (count,))
    with T.SimtVF(threads=128):
        for i in T.Parallel(count):
            dst_flat[i] = T.Cast(dst.dtype, src_flat[i])


@T.macro
def _fill(dst, value):
    count = 1
    for dim in dst.shape:
        count *= dim
    flat = T.reshape(dst, (count,))
    with T.SimtVF(threads=128):
        for i in T.Parallel(count):
            flat[i] = T.Cast(dst.dtype, value)


@T.macro
def _exp(dst, src):
    with T.SimtVF(threads=128):
        for i in T.Parallel(src.shape[0]):
            dst[i] = T.exp(src[i])


@T.macro
def _sigmoid(dst, src):
    count = src.shape[0] * src.shape[1]
    dst_flat = T.reshape(dst, (count,))
    src_flat = T.reshape(src, (count,))
    with T.SimtVF(threads=128):
        for i in T.Parallel(count):
            dst_flat[i] = 1 / (1 + T.exp(-src_flat[i]))


def make_kda_verify_kernel(
    B: int,
    T_len: int,
    total_tokens: int,
    H: int,
    D: int,
    num_blocks: int,
    state_rows_stride: int,
    use_lower_bound: bool,
    write_decay: bool,
    write_norm_k: bool,
    store_raw_gate: bool,
    num_aic: int,
    packed_qkv: bool = False,
    index_stride: int = 1,
    gate_stride: int = 0,
):
    # Compile-time pair ranges make the Cube and both AIV credit counts agree.
    assert T_len in (4, 8) and D == 128 and (B > 0) and (H > 0) and (state_rows_stride >= H * D)
    state_total_rows = (num_blocks - 1) * state_rows_stride + H * D if num_blocks > 0 else H * D
    P_M = 16
    total_tasks = B * H
    pairs_total = (total_tasks + 1) // 2
    actual_aic = min(num_aic, pairs_total)
    base_pairs = pairs_total // actual_aic
    rem_pairs = pairs_total % actual_aic
    even_tasks = total_tasks % 2 == 0
    scalar_pitch = (H + BETA_ALIGNMENT - 1) // BETA_ALIGNMENT * BETA_ALIGNMENT
    qkv_H = 3 * H if packed_qkv else H
    k_head_off = H if packed_qkv else 0
    v_head_off = 2 * H if packed_qkv else 0
    gate_stride = gate_stride or H * D
    total_tokens = T.dynamic("total_tokens")

    @T.prim_func
    def kda_recoverssm_verify_cube(
        Q: T.Tensor((1, total_tokens, qkv_H, D), "bfloat16"),
        K: T.Tensor((1, total_tokens, qkv_H, D), "bfloat16"),
        V: T.Tensor((1, total_tokens, qkv_H, D), "bfloat16"),
        RawG: T.StridedTensor((1, total_tokens, H, D), (total_tokens * gate_stride, gate_stride, D, 1), "bfloat16"),
        RawBeta: T.Tensor((1, total_tokens, H), "bfloat16"),
        A_log: T.Tensor((H,), "float32"),
        DtBias: T.Tensor((H, D), "float32"),
        State: T.Tensor((state_total_rows, D), "float32"),
        CorrCache: T.Tensor((B, H, T_len, D), "float32"),
        KgCache: T.Tensor((B, H, T_len, 2 * D), "bfloat16"),
        Out: T.Tensor((1, total_tokens, H, D), "bfloat16"),
        DecayCache: T.Tensor((B, H, T_len, D), "bfloat16"),
        NormKeyCache: T.Tensor((B, H, T_len, D), "bfloat16"),
        CuSeqlens: T.Tensor((B + 1,), "int32"),
        StateIndices: T.StridedTensor((B,), (index_stride,), "int32"),
        P_ws: T.Tensor((actual_aic * 2, 2, P_M, D), "float32"),
        Y_ws: T.Tensor((actual_aic * 2, 2, P_M, D), "float32"),
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        with T.Kernel(actual_aic) as cid:
            # Four L1 checkpoints prefetch two pairs ahead; two slots carry P/Y.
            P_l1_0 = T.alloc_l1((P_M, D), "float32")
            P_l1_1 = T.alloc_l1((P_M, D), "float32")
            S_l1_0 = T.alloc_l1((D, D), "float32")
            S_l1_1 = T.alloc_l1((D, D), "float32")
            S_l1_2 = T.alloc_l1((D, D), "float32")
            S_l1_3 = T.alloc_l1((D, D), "float32")
            Y_l0_0 = T.alloc_l0c((P_M, D), "float32")
            Y_l0_1 = T.alloc_l0c((P_M, D), "float32")
            a_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            a_exp_all_ub = T.alloc_shared((scalar_pitch,), "float32")
            beta_b_bf = T.alloc_shared((T_len, scalar_pitch), "bfloat16")
            beta_b_f = T.alloc_shared((T_len, scalar_pitch), "float32")
            beta_b_sig = T.alloc_shared((T_len, scalar_pitch), "float32")
            q_bf_0 = T.alloc_shared((T_len, D), "bfloat16")
            k_bf_0 = T.alloc_shared((T_len, D), "bfloat16")
            v_bf_0 = T.alloc_shared((T_len, D), "bfloat16")
            g_bf_0 = T.alloc_shared((T_len, D), "bfloat16")
            dt_ub_0 = T.alloc_shared((1, D), "float32")
            q_bf_1 = T.alloc_shared((T_len, D), "bfloat16")
            k_bf_1 = T.alloc_shared((T_len, D), "bfloat16")
            v_bf_1 = T.alloc_shared((T_len, D), "bfloat16")
            g_bf_1 = T.alloc_shared((T_len, D), "bfloat16")
            dt_ub_1 = T.alloc_shared((1, D), "float32")
            kg_bf = T.alloc_shared((T_len, 2 * D), "bfloat16")
            k_out_bf = T.alloc_shared((T_len, D), "bfloat16")
            o_bf = T.alloc_shared((T_len, D), "bfloat16")
            zero_bf = T.alloc_shared((T_len, D), "bfloat16")
            q_f = T.alloc_shared((T_len, D), "float32")
            k_f = T.alloc_shared((T_len, D), "float32")
            q_hat = T.alloc_shared((T_len, D), "float32")
            k_hat = T.alloc_shared((T_len, D), "float32")
            v_f_0 = T.alloc_shared((T_len, D), "float32")
            v_f_1 = T.alloc_shared((T_len, D), "float32")
            g_raw = T.alloc_shared((T_len, D), "float32")
            G_ub = T.alloc_shared((T_len, D), "float32")
            P_ub = T.alloc_shared((P_M, D), "float32")
            Y_ub = T.alloc_shared((P_M, D), "float32")
            c_ub = T.alloc_shared((T_len, D), "float32")
            o_ub = T.alloc_shared((T_len, D), "float32")
            akk_0 = T.alloc_shared((64,), "float32")
            aqk_0 = T.alloc_shared((64,), "float32")
            diag_0 = T.alloc_shared((16,), "float32")
            akk_1 = T.alloc_shared((64,), "float32")
            aqk_1 = T.alloc_shared((64,), "float32")
            diag_1 = T.alloc_shared((16,), "float32")
            beta_cur = T.alloc_shared((16,), "float32")
            decay_bf = T.alloc_shared((T_len, D), "bfloat16")
            key_bf = T.alloc_shared((T_len, D), "bfloat16")
            s_args = T.alloc_shared((16,), "float32")
            s_meta = T.alloc_shared((16,), "int32")
            my_pairs = base_pairs if rem_pairs == 0 else base_pairs + T.if_then_else(cid < rem_pairs, 1, 0)
            pair_start = (
                cid * base_pairs
                if rem_pairs == 0
                else cid * base_pairs + T.if_then_else(cid < rem_pairs, cid, rem_pairs)
            )
            with T.Cube():
                # FIX completion releases each accumulator before the next GEMM.
                T.ascend_set_flag("FIX_M", 0)
                T.ascend_set_flag("FIX_M", 1)
                pt0_0 = 2 * pair_start
                ps0_0 = StateIndices[pt0_0 // H]
                if ps0_0 > null_block_id:
                    r0_0 = ps0_0 * state_rows_stride + pt0_0 % H * D
                    T.copy(State[r0_0 : r0_0 + D, 0:D], S_l1_0)
                pt1_0 = pt0_0 + 1
                if even_tasks or pt1_0 < total_tasks:
                    ps1_0 = StateIndices[pt1_0 // H]
                    if ps1_0 > null_block_id:
                        r1_0 = ps1_0 * state_rows_stride + pt1_0 % H * D
                        T.copy(State[r1_0 : r1_0 + D, 0:D], S_l1_1)
                if my_pairs > 1:
                    pt0_1 = 2 * (pair_start + 1)
                    ps0_1 = StateIndices[pt0_1 // H]
                    if ps0_1 > null_block_id:
                        r0_1 = ps0_1 * state_rows_stride + pt0_1 % H * D
                        T.copy(State[r0_1 : r0_1 + D, 0:D], S_l1_2)
                    pt1_1 = pt0_1 + 1
                    if even_tasks or pt1_1 < total_tasks:
                        ps1_1 = StateIndices[pt1_1 // H]
                        if ps1_1 > null_block_id:
                            r1_1 = ps1_1 * state_rows_stride + pt1_1 % H * D
                            T.copy(State[r1_1 : r1_1 + D, 0:D], S_l1_3)
                for p in T.serial(my_pairs):
                    slot = p % 2
                    tid0 = 2 * (pair_start + p)
                    tid1 = tid0 + 1
                    s0 = StateIndices[tid0 // H]
                    valid0 = s0 > null_block_id
                    valid1 = (
                        StateIndices[tid1 // H] > null_block_id
                        if even_tasks
                        else T.if_then_else(
                            tid1 < total_tasks, StateIndices[T.min(tid1, total_tasks - 1) // H] > null_block_id, False
                        )
                    )
                    if slot == 0:
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 0)
                    else:
                        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 1)
                    if valid0:
                        T.copy(P_ws[cid * 2, slot, 0:P_M, 0:D], P_l1_0)
                        T.ascend_set_flag("MTE2_MTE1", 0)
                    if valid1:
                        T.copy(P_ws[cid * 2 + 1, slot, 0:P_M, 0:D], P_l1_1)
                        T.ascend_set_flag("MTE2_MTE1", 1)
                    if valid0:
                        T.ascend_wait_flag("MTE2_MTE1", 0)
                        T.ascend_wait_flag("FIX_M", 0)
                        if slot == 0:
                            T.gemm(P_l1_0, S_l1_0, Y_l0_0, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_0, S_l1_2, Y_l0_0, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 0)
                        T.ascend_set_flag("M_FIX", 0)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                    if p + 2 < my_pairs:
                        ntid0 = tid0 + 4
                        ns0 = StateIndices[ntid0 // H]
                        if ns0 > null_block_id:
                            nr0 = ns0 * state_rows_stride + ntid0 % H * D
                            if slot == 0:
                                T.copy(State[nr0 : nr0 + D, 0:D], S_l1_0)
                            else:
                                T.copy(State[nr0 : nr0 + D, 0:D], S_l1_2)
                    if valid0:
                        T.ascend_wait_flag("M_FIX", 0)
                        T.copy(Y_l0_0, Y_ws[cid * 2, slot, 0:P_M, 0:D])
                        T.ascend_set_flag("FIX_M", 0)
                    if valid1:
                        T.ascend_wait_flag("MTE2_MTE1", 1)
                        T.ascend_wait_flag("FIX_M", 1)
                        if slot == 0:
                            T.gemm(P_l1_1, S_l1_1, Y_l0_1, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(P_l1_1, S_l1_3, Y_l0_1, transpose_B=True, clear_accum=True)
                        T.ascend_set_flag("MTE1_MTE2", 1)
                        T.ascend_set_flag("M_FIX", 1)
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                    if p + 2 < my_pairs:
                        ntid1 = tid1 + 4
                        if even_tasks or ntid1 < total_tasks:
                            ns1 = StateIndices[ntid1 // H]
                            if ns1 > null_block_id:
                                nr1 = ns1 * state_rows_stride + ntid1 % H * D
                                if slot == 0:
                                    T.copy(State[nr1 : nr1 + D, 0:D], S_l1_1)
                                else:
                                    T.copy(State[nr1 : nr1 + D, 0:D], S_l1_3)
                    if valid1:
                        T.ascend_wait_flag("M_FIX", 1)
                        T.copy(Y_l0_1, Y_ws[cid * 2 + 1, slot, 0:P_M, 0:D])
                        T.ascend_set_flag("FIX_M", 1)
                    if slot == 0:
                        T.ascend_cross_core_set_flag(2, "PIPE_FIX", 2)
                    else:
                        T.ascend_cross_core_set_flag(2, "PIPE_FIX", 3)
                T.ascend_wait_flag("FIX_M", 0)
                T.ascend_wait_flag("FIX_M", 1)
            with T.Vector(2) as vid:
                # Keep per-layer UB state independent on the two physical AIVs.
                q_hat[0, 0] = T.float32(0.0)
                k_hat[0, 0] = T.float32(0.0)
                G_ub[0, 0] = T.float32(0.0)
                akk_0[0] = T.float32(0.0)
                aqk_0[0] = T.float32(0.0)
                diag_0[0] = T.float32(0.0)
                akk_1[0] = T.float32(0.0)
                aqk_1[0] = T.float32(0.0)
                diag_1[0] = T.float32(0.0)
                if use_lower_bound:
                    s_args[1] = lower_bound
                else:
                    s_args[1] = T.float32(0.0)
                s_meta[0] = T.int32(-1)
                s_meta[1] = T.int32(0)
                s_meta[2] = T.int32(0)
                if scalar_pitch != H:
                    _fill(a_all_ub, 0)
                    _fill(beta_b_bf, 0)
                    T.ascend_set_flag("V_MTE2", 5)
                    T.ascend_wait_flag("V_MTE2", 5)
                T.copy(A_log[0:H], a_all_ub[0:H])
                T.ascend_set_flag("MTE2_V", 3)
                if T_len < 8:
                    _fill(P_ub, T.float32(0.0))
                T.ascend_set_flag("V_MTE2", 0)
                T.ascend_set_flag("V_MTE2", 2)
                T.ascend_set_flag("V_MTE2", 1)
                T.ascend_set_flag("MTE3_V", 0)
                T.ascend_set_flag("MTE3_V", 1)
                T.ascend_set_flag("MTE3_V", 2)
                if write_decay or write_norm_k:
                    T.ascend_set_flag("MTE3_V", 3)
                T.ascend_set_flag("S_V", 3)
                T.ascend_set_flag("S_V", 4)
                tid_init = 2 * pair_start + vid
                if even_tasks or tid_init < total_tasks:
                    b_init = tid_init // H
                    h_init = tid_init % H
                    s_init = StateIndices[b_init]
                    if s_init > null_block_id:
                        bos_init = CuSeqlens[b_init]
                        qlen_init = CuSeqlens[b_init + 1] - bos_init
                        T.ascend_wait_flag("V_MTE2", 0)
                        T.copy(DtBias[h_init : h_init + 1, 0:D], dt_ub_0)
                        if qlen_init == T_len:
                            T.copy(Q[0, bos_init : bos_init + T_len, h_init, 0:D], q_bf_0)
                            T.copy(K[0, bos_init : bos_init + T_len, h_init + k_head_off, 0:D], k_bf_0)
                            T.copy(V[0, bos_init : bos_init + T_len, h_init + v_head_off, 0:D], v_bf_0)
                            T.copy(RawG[0, bos_init : bos_init + T_len, h_init, 0:D], g_bf_0)
                        else:
                            _fill(q_bf_0, 0)
                            _fill(k_bf_0, 0)
                            _fill(v_bf_0, 0)
                            _fill(g_bf_0, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            for t in T.serial(T_len):
                                if t < qlen_init:
                                    T.copy(Q[0, bos_init + t, h_init, 0:D], q_bf_0[t, 0:D])
                                    T.copy(K[0, bos_init + t, h_init + k_head_off, 0:D], k_bf_0[t, 0:D])
                                    T.copy(V[0, bos_init + t, h_init + v_head_off, 0:D], v_bf_0[t, 0:D])
                                    T.copy(RawG[0, bos_init + t, h_init, 0:D], g_bf_0[t, 0:D])
                        T.ascend_set_flag("MTE2_V", 0)
                        if qlen_init == T_len:
                            T.copy(RawBeta[0, bos_init : bos_init + T_len, 0:H], beta_b_bf[:, 0:H])
                        else:
                            _fill(beta_b_bf, 0)
                            T.ascend_set_flag("V_MTE2", 5)
                            T.ascend_wait_flag("V_MTE2", 5)
                            for t in T.serial(T_len):
                                if t < qlen_init:
                                    T.copy(RawBeta[0, bos_init + t, 0:H], beta_b_bf[t, 0:H])
                        T.ascend_set_flag("MTE2_V", 4)
                        s_meta[0] = b_init
                        s_meta[2] = T.int32(1)
                T.ascend_wait_flag("MTE2_V", 3)
                _exp(a_exp_all_ub, a_all_ub)
                T.ascend_set_flag("V_S", 0)
                T.ascend_wait_flag("V_S", 0)
                for step in T.serial(my_pairs + 1):
                    if step < my_pairs:
                        cur_slot = step % 2
                        cur_tid = 2 * (pair_start + step) + vid
                        cur_in_bounds = True if even_tasks else cur_tid < total_tasks
                        if cur_in_bounds:
                            cb = cur_tid // H
                            ch = cur_tid % H
                            cs_idx = StateIndices[cb]
                            cbos = CuSeqlens[cb]
                            cqlen = CuSeqlens[cb + 1] - cbos
                            if cs_idx > null_block_id:
                                s_args[0] = a_exp_all_ub[ch]
                                if cur_slot == 0:
                                    T.ascend_wait_flag("MTE2_V", 0)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    _pack_records(k_bf_0, g_bf_0, kg_bf, k_out_bf, T_len, store_raw_gate)
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_0, T_len * D)
                                    _cast(k_f, k_bf_0, T_len * D)
                                    T.ascend_wait_flag("S_V", 3)
                                    _cast(v_f_0, v_bf_0, T_len * D)
                                    _cast(g_raw, g_bf_0, T_len * D)
                                else:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    _pack_records(k_bf_1, g_bf_1, kg_bf, k_out_bf, T_len, store_raw_gate)
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_1, T_len * D)
                                    _cast(k_f, k_bf_1, T_len * D)
                                    T.ascend_wait_flag("S_V", 4)
                                    _cast(v_f_1, v_bf_1, T_len * D)
                                    _cast(g_raw, g_bf_1, T_len * D)
                                T.ascend_wait_flag("V_MTE3", 0)
                                if store_raw_gate:
                                    if cqlen == T_len:
                                        T.copy(kg_bf, KgCache[cb, ch, 0:T_len, 0 : 2 * D])
                                    else:
                                        for t in T.serial(T_len):
                                            if t < cqlen:
                                                T.copy(kg_bf[t, 0 : 2 * D], KgCache[cb, ch, t, 0 : 2 * D])
                                elif cqlen == T_len:
                                    T.copy(k_out_bf, KgCache[cb, ch, 0:T_len, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < cqlen:
                                            T.copy(k_out_bf[t, 0:D], KgCache[cb, ch, t, 0:D])
                                T.ascend_set_flag("MTE3_V", 0)
                        if step + 1 < my_pairs:
                            next_tid = cur_tid + 2
                            if even_tasks or next_tid < total_tasks:
                                nb = next_tid // H
                                nh = next_tid % H
                                ns_idx = StateIndices[nb]
                                if ns_idx > null_block_id:
                                    nbos = CuSeqlens[nb]
                                    nqlen = CuSeqlens[nb + 1] - nbos
                                    if cur_slot == 0:
                                        T.ascend_wait_flag("V_MTE2", 2)
                                        T.copy(DtBias[nh : nh + 1, 0:D], dt_ub_1)
                                        if nqlen == T_len:
                                            T.copy(Q[0, nbos : nbos + T_len, nh, 0:D], q_bf_1)
                                            T.copy(K[0, nbos : nbos + T_len, nh + k_head_off, 0:D], k_bf_1)
                                            T.copy(V[0, nbos : nbos + T_len, nh + v_head_off, 0:D], v_bf_1)
                                            T.copy(RawG[0, nbos : nbos + T_len, nh, 0:D], g_bf_1)
                                        else:
                                            _fill(q_bf_1, 0)
                                            _fill(k_bf_1, 0)
                                            _fill(v_bf_1, 0)
                                            _fill(g_bf_1, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(T_len):
                                                if t < nqlen:
                                                    T.copy(Q[0, nbos + t, nh, 0:D], q_bf_1[t, 0:D])
                                                    T.copy(K[0, nbos + t, nh + k_head_off, 0:D], k_bf_1[t, 0:D])
                                                    T.copy(V[0, nbos + t, nh + v_head_off, 0:D], v_bf_1[t, 0:D])
                                                    T.copy(RawG[0, nbos + t, nh, 0:D], g_bf_1[t, 0:D])
                                        T.ascend_set_flag("MTE2_V", 2)
                                    else:
                                        T.ascend_wait_flag("V_MTE2", 0)
                                        T.copy(DtBias[nh : nh + 1, 0:D], dt_ub_0)
                                        if nqlen == T_len:
                                            T.copy(Q[0, nbos : nbos + T_len, nh, 0:D], q_bf_0)
                                            T.copy(K[0, nbos : nbos + T_len, nh + k_head_off, 0:D], k_bf_0)
                                            T.copy(V[0, nbos : nbos + T_len, nh + v_head_off, 0:D], v_bf_0)
                                            T.copy(RawG[0, nbos : nbos + T_len, nh, 0:D], g_bf_0)
                                        else:
                                            _fill(q_bf_0, 0)
                                            _fill(k_bf_0, 0)
                                            _fill(v_bf_0, 0)
                                            _fill(g_bf_0, 0)
                                            T.ascend_set_flag("V_MTE2", 5)
                                            T.ascend_wait_flag("V_MTE2", 5)
                                            for t in T.serial(T_len):
                                                if t < nqlen:
                                                    T.copy(Q[0, nbos + t, nh, 0:D], q_bf_0[t, 0:D])
                                                    T.copy(K[0, nbos + t, nh + k_head_off, 0:D], k_bf_0[t, 0:D])
                                                    T.copy(V[0, nbos + t, nh + v_head_off, 0:D], v_bf_0[t, 0:D])
                                                    T.copy(RawG[0, nbos + t, nh, 0:D], g_bf_0[t, 0:D])
                                        T.ascend_set_flag("MTE2_V", 0)
                        if cur_in_bounds:
                            cb = cur_tid // H
                            ch = cur_tid % H
                            cs_idx = StateIndices[cb]
                            cbos = CuSeqlens[cb]
                            cqlen = CuSeqlens[cb + 1] - cbos
                            if cs_idx > null_block_id:
                                T.ascend_wait_flag("MTE3_V", 1)
                                if write_decay or write_norm_k:
                                    T.ascend_wait_flag("MTE3_V", 3)
                                if cur_slot == 0:
                                    _preprocess(
                                        s_args,
                                        q_f,
                                        k_f,
                                        q_hat,
                                        k_hat,
                                        g_raw,
                                        dt_ub_0,
                                        G_ub,
                                        P_ub,
                                        T_len,
                                        use_lower_bound,
                                    )
                                    T.ascend_set_flag("V_MTE2", 0)
                                else:
                                    _preprocess(
                                        s_args,
                                        q_f,
                                        k_f,
                                        q_hat,
                                        k_hat,
                                        g_raw,
                                        dt_ub_1,
                                        G_ub,
                                        P_ub,
                                        T_len,
                                        use_lower_bound,
                                    )
                                    T.ascend_set_flag("V_MTE2", 2)
                                T.ascend_set_flag("V_MTE3", 1)
                                T.ascend_wait_flag("V_MTE3", 1)
                                T.copy(P_ub, P_ws[cid * 2 + vid, cur_slot, 0:P_M, 0:D])
                                T.ascend_set_flag("MTE3_V", 1)
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if write_decay or write_norm_k:
                                    if write_decay:
                                        # Publish converted BF16 records only after the VF has retired.
                                        _cast(decay_bf, G_ub, T_len * D)
                                        T.ascend_set_flag("V_MTE3", 6)
                                        T.ascend_wait_flag("V_MTE3", 6)
                                        if cqlen == T_len:
                                            T.copy(decay_bf, DecayCache[cb, ch, 0:T_len, 0:D])
                                        else:
                                            for t in T.serial(T_len):
                                                if t < cqlen:
                                                    T.copy(decay_bf[t, 0:D], DecayCache[cb, ch, t, 0:D])
                                    if write_norm_k:
                                        _cast(key_bf, k_hat, T_len * D)
                                        T.ascend_set_flag("V_MTE3", 6)
                                        T.ascend_wait_flag("V_MTE3", 6)
                                        if cqlen == T_len:
                                            T.copy(key_bf, NormKeyCache[cb, ch, 0:T_len, 0:D])
                                        else:
                                            for t in T.serial(T_len):
                                                if t < cqlen:
                                                    T.copy(key_bf[t, 0:D], NormKeyCache[cb, ch, t, 0:D])
                                    T.ascend_set_flag("MTE3_V", 3)
                            else:
                                if cur_slot == 0:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                                else:
                                    T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                                if s_meta[1] == T.int32(0):
                                    _fill(zero_bf, 0)
                                    T.ascend_set_flag("V_MTE3", 4)
                                    T.ascend_wait_flag("V_MTE3", 4)
                                    s_meta[1] = T.int32(1)
                                if cqlen == T_len:
                                    T.copy(zero_bf, Out[0, cbos : cbos + T_len, ch, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < cqlen:
                                            T.copy(zero_bf[t, 0:D], Out[0, cbos + t, ch, 0:D])
                        elif cur_slot == 0:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 0)
                        else:
                            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 1)
                    if step == 0:
                        if s_meta[2] == T.int32(1):
                            T.ascend_wait_flag("MTE2_V", 4)
                            _cast(beta_b_f, beta_b_bf, T_len * scalar_pitch)
                            _sigmoid(beta_b_sig, beta_b_f)
                    if step > 0:
                        prev_p = step - 1
                        prev_slot = prev_p % 2
                        prev_tid = 2 * (pair_start + prev_p) + vid
                        if prev_slot == 0:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 2)
                        else:
                            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 3)
                        if even_tasks or prev_tid < total_tasks:
                            pb = prev_tid // H
                            ph = prev_tid % H
                            ps_idx = StateIndices[pb]
                            if ps_idx > null_block_id:
                                pbos = CuSeqlens[pb]
                                pqlen = CuSeqlens[pb + 1] - pbos
                                T.ascend_wait_flag("V_MTE2", 1)
                                T.copy(Y_ws[cid * 2 + vid, prev_slot, 0:P_M, 0:D], Y_ub)
                                T.ascend_set_flag("MTE2_V", 1)
                                T.ascend_wait_flag("MTE2_V", 1)
                                T.ascend_wait_flag("MTE3_V", 2)
                                if prev_slot == 0:
                                    T.ascend_wait_flag("V_S", 3)
                                else:
                                    T.ascend_wait_flag("V_S", 4)
                                if s_meta[0] != pb:
                                    T.ascend_set_flag("V_MTE2", 4)
                                    T.ascend_wait_flag("V_MTE2", 4)
                                    if pqlen == T_len:
                                        T.copy(RawBeta[0, pbos : pbos + T_len, 0:H], beta_b_bf[:, 0:H])
                                    else:
                                        _fill(beta_b_bf, 0)
                                        T.ascend_set_flag("V_MTE2", 5)
                                        T.ascend_wait_flag("V_MTE2", 5)
                                        for t in T.serial(T_len):
                                            if t < pqlen:
                                                T.copy(RawBeta[0, pbos + t, 0:H], beta_b_bf[t, 0:H])
                                    T.ascend_set_flag("MTE2_V", 4)
                                    T.ascend_wait_flag("MTE2_V", 4)
                                    _cast(beta_b_f, beta_b_bf, T_len * scalar_pitch)
                                    _sigmoid(beta_b_sig, beta_b_f)
                                    T.ascend_set_flag("V_S", 0)
                                    T.ascend_wait_flag("V_S", 0)
                                    s_meta[0] = pb
                                for t in T.serial(T_len):
                                    if t < pqlen:
                                        beta_cur[t] = beta_b_sig[t, ph]
                                    else:
                                        beta_cur[t] = T.float32(0.0)
                                if prev_slot == 0:
                                    _solve(akk_0, aqk_0, diag_0, beta_cur, v_f_0, Y_ub, c_ub, o_ub, T_len)
                                    T.ascend_set_flag("S_V", 3)
                                else:
                                    _solve(akk_1, aqk_1, diag_1, beta_cur, v_f_1, Y_ub, c_ub, o_ub, T_len)
                                    T.ascend_set_flag("S_V", 4)
                                T.ascend_set_flag("V_MTE2", 1)
                                T.ascend_set_flag("V_MTE3", 2)
                                _cast(o_bf, o_ub, T_len * D)
                                T.ascend_set_flag("V_MTE3", 3)
                                T.ascend_wait_flag("V_MTE3", 2)
                                if pqlen == T_len:
                                    T.copy(c_ub, CorrCache[pb, ph, 0:T_len, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < pqlen:
                                            T.copy(c_ub[t, 0:D], CorrCache[pb, ph, t, 0:D])
                                T.ascend_wait_flag("V_MTE3", 3)
                                if pqlen == T_len:
                                    T.copy(o_bf, Out[0, pbos : pbos + T_len, ph, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < pqlen:
                                            T.copy(o_bf[t, 0:D], Out[0, pbos + t, ph, 0:D])
                                T.ascend_set_flag("MTE3_V", 2)
                    if step < my_pairs:
                        cur_slot_g = step % 2
                        cur_tid_g = 2 * (pair_start + step) + vid
                        if even_tasks or cur_tid_g < total_tasks:
                            if StateIndices[cur_tid_g // H] > null_block_id:
                                if cur_slot_g == 0:
                                    _gram(G_ub, k_hat, q_hat, akk_0, aqk_0, diag_0, T_len)
                                    T.ascend_set_flag("V_S", 3)
                                else:
                                    _gram(G_ub, k_hat, q_hat, akk_1, aqk_1, diag_1, T_len)
                                    T.ascend_set_flag("V_S", 4)
                T.ascend_wait_flag("V_MTE2", 0)
                T.ascend_wait_flag("V_MTE2", 2)
                T.ascend_wait_flag("V_MTE2", 1)
                T.ascend_wait_flag("MTE3_V", 0)
                T.ascend_wait_flag("MTE3_V", 1)
                T.ascend_wait_flag("MTE3_V", 2)
                if write_decay or write_norm_k:
                    T.ascend_wait_flag("MTE3_V", 3)
                T.ascend_wait_flag("S_V", 3)
                T.ascend_wait_flag("S_V", 4)

    return kda_recoverssm_verify_cube
