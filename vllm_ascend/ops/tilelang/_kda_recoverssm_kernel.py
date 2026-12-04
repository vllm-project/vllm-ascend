# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A5 Cube/Vector short-window Verify, adapted from vllm-ascend PR #24470.

FP32 checkpoint projections for the entire window execute on Cube. Two AIVs
prepare independent heads and solve their small correction recurrences while
Cube prefetches four checkpoints through an L1 ring. Two GM slots pipeline the
producer/consumer handoff; their storage belongs to each layer's record owner.
The public derived records retain their BF16 ABI.
"""

import tilelang.ascend.language as T

BETA_ALIGNMENT = 16  # BF16 MTE rows start on a 32-byte UB boundary.


def _gen_block_a_kg_pack(T_len: int, buf: int, store_raw_gate: bool) -> str:
    if store_raw_gate:
        lines = [
            "{",
            f"  __ubuf__ bfloat16_t* kp = (__ubuf__ bfloat16_t*)k_bf_{buf}.data();",
            f"  __ubuf__ bfloat16_t* gp = (__ubuf__ bfloat16_t*)g_bf_{buf}.data();",
            "  __ubuf__ bfloat16_t* kgp = (__ubuf__ bfloat16_t*)kg_bf.data();",
            "  __VEC_SCOPE__ {",
            "    auto pg16 = pset_b16(PAT_ALL);",
            "    pto::RegTensor<bfloat16_t> vk, vg;",
        ]
        for t in range(T_len):
            lines.append(f"    vlds(vk, kp, {t * 128}, NORM);")
            lines.append(f"    vlds(vg, gp, {t * 128}, NORM);")
            lines.append(f"    vsts(vk, kgp, {t * 256}, NORM_B16, pg16);")
            lines.append(f"    vsts(vg, kgp, {t * 256 + 128}, NORM_B16, pg16);")
        lines.append("  }")
        lines.append("}")
        return "\n".join(lines)
    # store_raw_gate=False: pack only K (128 bf16/row) into k_out_bf
    lines = [
        "{",
        f"  __ubuf__ bfloat16_t* kp = (__ubuf__ bfloat16_t*)k_bf_{buf}.data();",
        "  __ubuf__ bfloat16_t* kop = (__ubuf__ bfloat16_t*)k_out_bf.data();",
        "  __VEC_SCOPE__ {",
        "    auto pg16 = pset_b16(PAT_ALL);",
        "    pto::RegTensor<bfloat16_t> vk;",
    ]
    for t in range(T_len):
        lines.append(f"    vlds(vk, kp, {t * 128}, NORM);")
        lines.append(f"    vsts(vk, kop, {t * 128}, NORM_B16, pg16);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _gen_block_nb_fused_preprocess(T_len: int, use_lower_bound: bool, buf: int) -> str:
    """Zero-V2S fused Q/K L2-norm + dt_bias + Gate + step decay d_t + cumprod expG + P_ub.
    Stores ALL d_0..d_{T-1} = exp(gate[0..T-1]) into G_ub[0..T-1] (ready for both Gram
    and optional PR #1 `decay_cache`), and normalized_k into k_hat (ready for `normalized_key_cache`).
    """
    # Normalize all tokens before Cube consumes their decayed Q/K probes.
    lines = [
        "{",
        "  __ubuf__ float* sap = (__ubuf__ float*)s_args.data();",
        "  float neg_a_val = -sap[0];",
    ]
    if use_lower_bound:
        lines.append("  float lb_val = sap[1];")
    lines.extend(
        [
            "  __ubuf__ float* qfp = (__ubuf__ float*)q_f.data();",
            "  __ubuf__ float* kfp = (__ubuf__ float*)k_f.data();",
            "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
            "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
            "  __ubuf__ float* grp = (__ubuf__ float*)g_raw.data();",
            f"  __ubuf__ float* dtp = (__ubuf__ float*)dt_ub_{buf}.data();",
            "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
            "  __ubuf__ float* Pp = (__ubuf__ float*)P_ub.data();",
            "  __VEC_SCOPE__ {",
            "    auto pg32 = pset_b32(PAT_ALL);",
            "    uint32_t one = 1;",
            "    auto pg1 = pto::CreatePredicate<float>(one);",
            "    pto::RegTensor<float> vdt0, vdt1, vexpG0, vexpG1, vone, vscale;",
            "    pto::RegTensor<float> vq0, vq1, vk0, vk1, vt0, vt1, vrq, vrk, vsq, vsk;",
            "    pto::RegTensor<float> vg0, vg1, va0, va1, vd0, vd1;",
        ]
    )
    if use_lower_bound:
        lines.append("    pto::RegTensor<float> vlb;")
        lines.append("    vdup(vlb, lb_val, pg32, MODE_ZEROING);")
    else:
        lines.append("    pto::RegTensor<float> vr0, vr1;")
    lines.extend(
        [
            "    vdup(vone, 1.0f, pg1, MODE_ZEROING);",
            "    vdup(vscale, 0.08838834764831845f, pg1, MODE_ZEROING);",
            "    vlds(vdt0, dtp, 0, NORM);",
            "    vlds(vdt1, dtp, 64, NORM);",
        ]
    )
    for t in range(T_len):
        off0 = t * 128
        off1 = off0 + 64
        pq0 = (T_len + t) * 128
        pq1 = pq0 + 64
        lines.append(f"    vlds(vq0, qfp, {off0}, NORM);")
        lines.append(f"    vlds(vq1, qfp, {off1}, NORM);")
        lines.append(f"    vlds(vk0, kfp, {off0}, NORM);")
        lines.append(f"    vlds(vk1, kfp, {off1}, NORM);")
        lines.append("    vmul(vt0, vq0, vq0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vq1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrq, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vk0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vk1, pg32, MODE_ZEROING);")
        lines.append("    vadd(vt0, vt0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vcadd(vrk, vt0, pg32, MODE_ZEROING);")
        if t == 0:
            lines.append("    vector_bool zero_q, zero_k;")
        lines.append("    vcmps_eq(zero_q, vrq, 0.0f, pg1);")
        lines.append("    vcmps_eq(zero_k, vrk, 0.0f, pg1);")
        lines.append("    vsel(vrq, vone, vrq, zero_q);")
        lines.append("    vsel(vrk, vone, vrk, zero_k);")
        lines.append("    vsqrt(vsq, vrq, pg1, MODE_ZEROING);")
        lines.append("    vsqrt(vsk, vrk, pg1, MODE_ZEROING);")
        lines.append("    vdiv(vrq, vscale, vsq, pg1);")
        lines.append("    vdiv(vrk, vone, vsk, pg1);")
        lines.append("    vdup(vt0, vrq, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vdup(vt1, vrk, pg32, POS_LOWEST, MODE_ZEROING);")
        lines.append("    vmul(vq0, vq0, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vq1, vq1, vt0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk0, vk0, vt1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vk1, vk1, vt1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vq0, qhp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vq1, qhp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk0, khp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vk1, khp, {off1}, NORM_B32, pg32);")
        lines.append(f"    vlds(vg0, grp, {off0}, NORM);")
        lines.append(f"    vlds(vg1, grp, {off1}, NORM);")
        lines.append("    vadd(vg0, vg0, vdt0, pg32, MODE_ZEROING);")
        lines.append("    vadd(vg1, vg1, vdt1, pg32, MODE_ZEROING);")
        if use_lower_bound:
            lines.append("    vmuls(va0, vg0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, vg1, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va0, vlb, va0, pg32, MODE_ZEROING);")
            lines.append("    vdiv(va1, vlb, va1, pg32, MODE_ZEROING);")
        else:
            lines.append("    vabs(va0, vg0, pg32);")
            lines.append("    vabs(va1, vg1, pg32);")
            lines.append("    vmuls(va0, va0, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, -1.0f, pg32, MODE_ZEROING);")
            lines.append("    vexp(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vexp(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vadds(va0, va0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vadds(va1, va1, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vln(va0, va0, pg32, MODE_ZEROING);")
            lines.append("    vln(va1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr0, vg0, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vmaxs(vr1, vg1, 0.0f, pg32, MODE_ZEROING);")
            lines.append("    vadd(va0, vr0, va0, pg32, MODE_ZEROING);")
            lines.append("    vadd(va1, vr1, va1, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va0, va0, neg_a_val, pg32, MODE_ZEROING);")
            lines.append("    vmuls(va1, va1, neg_a_val, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd0, va0, pg32, MODE_ZEROING);")
        lines.append("    vexp(vd1, va1, pg32, MODE_ZEROING);")
        # Store decay[t] = exp(gate[t]) for ALL t=0..T-1 (t=0 needed for decay_cache!)
        lines.append(f"    vsts(vd0, dp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vd1, dp, {off1}, NORM_B32, pg32);")
        if t == 0:
            lines.append("    vmuls(vexpG0, vd0, 1.0f, pg32, MODE_ZEROING);")
            lines.append("    vmuls(vexpG1, vd1, 1.0f, pg32, MODE_ZEROING);")
        else:
            lines.append("    vmul(vexpG0, vexpG0, vd0, pg32, MODE_ZEROING);")
            lines.append("    vmul(vexpG1, vexpG1, vd1, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt0, vk0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vk1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {off0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {off1}, NORM_B32, pg32);")
        lines.append("    vmul(vt0, vq0, vexpG0, pg32, MODE_ZEROING);")
        lines.append("    vmul(vt1, vq1, vexpG1, pg32, MODE_ZEROING);")
        lines.append(f"    vsts(vt0, Pp, {pq0}, NORM_B32, pg32);")
        lines.append(f"    vsts(vt1, Pp, {pq1}, NORM_B32, pg32);")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _gen_block_d_zero_vexp_gram(T_len: int, slot: int) -> str:
    """Zero-vexp register-resident intra-window Gram via backward step-decay products."""
    lines = [
        "{",
        "  __ubuf__ float* dp = (__ubuf__ float*)G_ub.data();",
        "  __ubuf__ float* khp = (__ubuf__ float*)k_hat.data();",
        "  __ubuf__ float* qhp = (__ubuf__ float*)q_hat.data();",
        f"  __ubuf__ float* akkp = (__ubuf__ float*)akk_{slot}.data();",
        f"  __ubuf__ float* aqkp = (__ubuf__ float*)aqk_{slot}.data();",
        f"  __ubuf__ float* dqp = (__ubuf__ float*)diag_{slot}.data();",
    ]
    for half_idx, h_off in enumerate((0, 64)):
        pair_base = half_idx * 32
        diag_base = half_idx * 8
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append("    uint32_t one = 1;")
        lines.append("    auto pg1 = pto::CreatePredicate<float>(one);")
        d_decls = ", ".join(f"vd{t}" for t in range(1, T_len))
        k_decls = ", ".join(f"vk{t}" for t in range(T_len))
        lines.append(f"    pto::RegTensor<float> {d_decls};")
        lines.append(f"    pto::RegTensor<float> {k_decls};")
        lines.append("    pto::RegTensor<float> vqt, vdec, vksd, vkk, vqk, vr1, vr2;")
        for t in range(1, T_len):
            lines.append(f"    vlds(vd{t}, dp, {t * 128 + h_off}, NORM);")
        for t in range(T_len):
            lines.append(f"    vlds(vk{t}, khp, {t * 128 + h_off}, NORM);")
        for t in range(T_len):
            lines.append(f"    vlds(vqt, qhp, {t * 128 + h_off}, NORM);")
            lines.append(f"    vmul(vqk, vqt, vk{t}, pg32, MODE_ZEROING);")
            lines.append("    vcadd(vr1, vqk, pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vr1, dqp, {diag_base + t}, ONEPT_B32, pg1);")
            base_t = t * (t - 1) // 2
            for s in range(t - 1, -1, -1):
                idx = base_t + s
                if s == t - 1:
                    lines.append(f"    vmul(vksd, vk{s}, vd{t}, pg32, MODE_ZEROING);")
                    if t > 1:
                        lines.append(f"    vmuls(vdec, vd{t}, 1.0f, pg32, MODE_ZEROING);")
                else:
                    lines.append(f"    vmul(vdec, vdec, vd{s + 1}, pg32, MODE_ZEROING);")
                    lines.append(f"    vmul(vksd, vk{s}, vdec, pg32, MODE_ZEROING);")
                lines.append(f"    vmul(vkk, vk{t}, vksd, pg32, MODE_ZEROING);")
                lines.append("    vmul(vqk, vqt, vksd, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr1, vkk, pg32, MODE_ZEROING);")
                lines.append("    vcadd(vr2, vqk, pg32, MODE_ZEROING);")
                lines.append(f"    vsts(vr1, akkp, {pair_base + idx}, ONEPT_B32, pg1);")
                lines.append(f"    vsts(vr2, aqkp, {pair_base + idx}, ONEPT_B32, pg1);")
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


def _gen_block_e_code(T_len: int, slot: int) -> str:
    n_pairs = T_len * (T_len - 1) // 2
    lines = [
        "{",
        f"  __ubuf__ float* akkp = (__ubuf__ float*)akk_{slot}.data();",
        f"  __ubuf__ float* aqkp = (__ubuf__ float*)aqk_{slot}.data();",
        f"  __ubuf__ float* dqp = (__ubuf__ float*)diag_{slot}.data();",
        "  __ubuf__ float* bp = (__ubuf__ float*)beta_cur.data();",
        f"  float akk_s[{n_pairs}], aqk_s[{n_pairs}], dq_s[{T_len}], b_s[{T_len}];",
        "#pragma unroll",
        f"  for (int i = 0; i < {n_pairs}; ++i) {{ "
        "akk_s[i] = -(akkp[i] + akkp[32 + i]); aqk_s[i] = aqkp[i] + aqkp[32 + i]; }",
        "#pragma unroll",
        f"  for (int t = 0; t < {T_len}; ++t) {{ dq_s[t] = dqp[t] + dqp[8 + t]; b_s[t] = bp[t]; }}",
        f"  __ubuf__ float* vfp = (__ubuf__ float*)v_f_{slot}.data();",
        "  __ubuf__ float* yp = (__ubuf__ float*)Y_ub.data();",
        "  __ubuf__ float* cp = (__ubuf__ float*)c_ub.data();",
        "  __ubuf__ float* op = (__ubuf__ float*)o_ub.data();",
    ]
    c_decls = ", ".join(f"vc{t}" for t in range(T_len))
    for h_off in (0, 64):
        lines.append("  __VEC_SCOPE__ {")
        lines.append("    auto pg32 = pset_b32(PAT_ALL);")
        lines.append(f"    pto::RegTensor<float> {c_decls};")
        lines.append("    pto::RegTensor<float> vv, vp, vo;")
        base = 0
        for t in range(T_len):
            off = t * 128 + h_off
            y_q_off = (T_len + t) * 128 + h_off
            lines.append(f"    vlds(vv, vfp, {off}, NORM);")
            lines.append(f"    vlds(vp, yp, {off}, NORM);")
            lines.append(f"    vsub(vc{t}, vv, vp, pg32, MODE_ZEROING);")
            for s in range(t):
                lines.append(f"    vaxpy(vc{t}, vc{s}, akk_s[{base + s}], pg32);")
            lines.append(f"    vmuls(vc{t}, vc{t}, b_s[{t}], pg32, MODE_ZEROING);")
            lines.append(f"    vsts(vc{t}, cp, {off}, NORM_B32, pg32);")
            lines.append(f"    vlds(vo, yp, {y_q_off}, NORM);")
            for s in range(t):
                lines.append(f"    vaxpy(vo, vc{s}, aqk_s[{base + s}], pg32);")
            lines.append(f"    vaxpy(vo, vc{t}, dq_s[{t}], pg32);")
            lines.append(f"    vsts(vo, op, {off}, NORM_B32, pg32);")
            base += t
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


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


def _source_function(name, code, parameters):
    native = (
        code.replace(".data()", "")
        .replace("pto::RegTensor<float>", "vector_f32")
        .replace("pto::RegTensor<bfloat16_t>", "vector_bf16")
        .replace("pto::CreatePredicate<float>(one)", "pset_b32(PAT_VL1)")
    )
    args = ", ".join("__ubuf__ " + dtype + "* " + name for name, dtype in parameters)
    return "__aicore__ inline void " + name + "(" + args + ") {\n" + native + "\n}\n"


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
    CODE_A_0 = _gen_block_a_kg_pack(T_len, 0, store_raw_gate)
    CODE_A_1 = _gen_block_a_kg_pack(T_len, 1, store_raw_gate)
    CODE_NB_0 = _gen_block_nb_fused_preprocess(T_len, use_lower_bound, 0)
    CODE_NB_1 = _gen_block_nb_fused_preprocess(T_len, use_lower_bound, 1)
    CODE_D_0 = _gen_block_d_zero_vexp_gram(T_len, 0)
    CODE_D_1 = _gen_block_d_zero_vexp_gram(T_len, 1)
    CODE_E_0 = _gen_block_e_code(T_len, 0)
    CODE_E_1 = _gen_block_e_code(T_len, 1)
    source = ""
    gate_stride = gate_stride or H * D
    source = source + _source_function(
        "kda_CODE_A_0",
        CODE_A_0,
        [("k_bf_0", "bfloat16_t"), ("g_bf_0", "bfloat16_t"), ("kg_bf", "bfloat16_t"), ("k_out_bf", "bfloat16_t")],
    )
    source = source + _source_function(
        "kda_CODE_NB_0",
        CODE_NB_0,
        [
            ("s_args", "float"),
            ("q_f", "float"),
            ("k_f", "float"),
            ("q_hat", "float"),
            ("k_hat", "float"),
            ("g_raw", "float"),
            ("dt_ub_0", "float"),
            ("G_ub", "float"),
            ("P_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_CODE_D_0",
        CODE_D_0,
        [
            ("G_ub", "float"),
            ("k_hat", "float"),
            ("q_hat", "float"),
            ("akk_0", "float"),
            ("aqk_0", "float"),
            ("diag_0", "float"),
        ],
    )
    source = source + _source_function(
        "kda_CODE_E_0",
        CODE_E_0,
        [
            ("akk_0", "float"),
            ("aqk_0", "float"),
            ("diag_0", "float"),
            ("beta_cur", "float"),
            ("v_f_0", "float"),
            ("Y_ub", "float"),
            ("c_ub", "float"),
            ("o_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_CODE_A_1",
        CODE_A_1,
        [("k_bf_1", "bfloat16_t"), ("g_bf_1", "bfloat16_t"), ("kg_bf", "bfloat16_t"), ("k_out_bf", "bfloat16_t")],
    )
    source = source + _source_function(
        "kda_CODE_NB_1",
        CODE_NB_1,
        [
            ("s_args", "float"),
            ("q_f", "float"),
            ("k_f", "float"),
            ("q_hat", "float"),
            ("k_hat", "float"),
            ("g_raw", "float"),
            ("dt_ub_1", "float"),
            ("G_ub", "float"),
            ("P_ub", "float"),
        ],
    )
    source = source + _source_function(
        "kda_CODE_D_1",
        CODE_D_1,
        [
            ("G_ub", "float"),
            ("k_hat", "float"),
            ("q_hat", "float"),
            ("akk_1", "float"),
            ("aqk_1", "float"),
            ("diag_1", "float"),
        ],
    )
    source = source + _source_function(
        "kda_CODE_E_1",
        CODE_E_1,
        [
            ("akk_1", "float"),
            ("aqk_1", "float"),
            ("diag_1", "float"),
            ("beta_cur", "float"),
            ("v_f_1", "float"),
            ("Y_ub", "float"),
            ("c_ub", "float"),
            ("o_ub", "float"),
        ],
    )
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
            T.import_source(source)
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
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_A_0",
                                            T.access_ptr(k_bf_0, "rw"),
                                            T.access_ptr(g_bf_0, "rw"),
                                            T.access_ptr(kg_bf, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE3", 0)
                                    _cast(q_f, q_bf_0, T_len * D)
                                    _cast(k_f, k_bf_0, T_len * D)
                                    T.ascend_wait_flag("S_V", 3)
                                    _cast(v_f_0, v_bf_0, T_len * D)
                                    _cast(g_raw, g_bf_0, T_len * D)
                                else:
                                    T.ascend_wait_flag("MTE2_V", 2)
                                    T.ascend_wait_flag("MTE3_V", 0)
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_A_1",
                                            T.access_ptr(k_bf_1, "rw"),
                                            T.access_ptr(g_bf_1, "rw"),
                                            T.access_ptr(kg_bf, "rw"),
                                            T.access_ptr(k_out_bf, "rw"),
                                        )
                                    )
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
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_NB_0",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_0, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_MTE2", 0)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_NB_1",
                                            T.access_ptr(s_args, "rw"),
                                            T.access_ptr(q_f, "rw"),
                                            T.access_ptr(k_f, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(g_raw, "rw"),
                                            T.access_ptr(dt_ub_1, "rw"),
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(P_ub, "rw"),
                                        )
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
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_E_0",
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                            T.access_ptr(beta_cur, "rw"),
                                            T.access_ptr(v_f_0, "rw"),
                                            T.access_ptr(Y_ub, "rw"),
                                            T.access_ptr(c_ub, "rw"),
                                            T.access_ptr(o_ub, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("S_V", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_E_1",
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                            T.access_ptr(beta_cur, "rw"),
                                            T.access_ptr(v_f_1, "rw"),
                                            T.access_ptr(Y_ub, "rw"),
                                            T.access_ptr(c_ub, "rw"),
                                            T.access_ptr(o_ub, "rw"),
                                        )
                                    )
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
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_D_0",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_0, "rw"),
                                            T.access_ptr(aqk_0, "rw"),
                                            T.access_ptr(diag_0, "rw"),
                                        )
                                    )
                                    T.ascend_set_flag("V_S", 3)
                                else:
                                    T.evaluate(
                                        T.call_extern(
                                            "handle",
                                            "kda_CODE_D_1",
                                            T.access_ptr(G_ub, "rw"),
                                            T.access_ptr(k_hat, "rw"),
                                            T.access_ptr(q_hat, "rw"),
                                            T.access_ptr(akk_1, "rw"),
                                            T.access_ptr(aqk_1, "rw"),
                                            T.access_ptr(diag_1, "rw"),
                                        )
                                    )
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
