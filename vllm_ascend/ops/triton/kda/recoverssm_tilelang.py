# SPDX-License-Identifier: Apache-2.0
"""TileLang-Ascend Cube+Vector WY Kernel for `_kda_recoverssm_verify_kernel` (Ascend 950DT).

Reformulates the T-step KDA speculative verification recurrence into:
  1. Single FP32 Cube GEMM per head: Y = P @ S_0^T where P = [K_eff; Q_eff] (16x128 FP32,
     exact 1-fractal Cube tile for both T=8 and T=4), S_0 = State[s, h] (128x128 FP32,
     transpose_B=True, zero layout transpose), with a 4-slot L1 State prefetch ring.
  2. General-B flat task scheduling (`tid -> (tid // H, tid % H)`):
     - Distributes `pairs_total = ceil(B * H / 2)` pairs evenly across up to `num_aic=32`
       AICs (64 AIVs), supporting ANY batch size `B >= 1` (e.g., `B=1..16+`, including
       `B=4`, `B=6`, `B=11`, `B=12`, `B=13`, odd `B`, and cross-batch AIC boundaries).
     - Handles cross-batch transitions seamlessly on both Cube and Vector (lazy per-batch
       `RawBeta` sigmoid reload, per-task `bos/qlen/StateIndices`, and mixed valid +
       `null_block_id` tasks on the same AIC without deadlock or overhead).
  3. Fully-fused register-resident A5 Vector pipeline:
     - Double-buffered 2D strided GM->UB MTE2 prefetch for Q, K, V, RawG, DtBias
     - Zero-V2S fused Q/K L2-norm + in-register rsqrt + vdup(POS_LOWEST) broadcast
       + dt_bias + Gate (softplus or lower_bound sigmoid) + step decays d_t = exp(gate[t])
       + cumprod exp(G) + P_ub packing
     - Optional PR #1 Ascend-950 FP32 `decay_cache` (exp(gate)) and `normalized_key_cache`
       (normalized_k) stores overlapped 100% with Cube GEMM (zero extra compute), plus
       `store_raw_gate=False` fast path writing only K into `kg_cache[..., :D]`
     - Zero-vexp register-resident intra-window Gram (28 pairs for T=8, 6 pairs for T=4)
       computing exp(G[t] - G[s]) via backward step-decay product in (0, 1]
     - 100% register-resident T-step scalar-weighted vector recurrence (vaxpy) for
       correction_cache (fp32) and core_attn_out (bf16 via native hardware TCVT CAST_RINT)
  4. 2-slot ping-pong CV software pipeline (P_ws / Y_ws).

ABI-compatible with `vllm_ascend.ops.triton.kda.recoverssm.kda_recoverssm_verify`
(supports ANY `B >= 1`, `decay_cache`, `normalized_key_cache`, `store_raw_gate`,
`record_capacity >= B`, `lower_bound=None` & `< 0`, `T=8` & `T=4`, ragged `query_start_loc`,
and `null_block_id`).
"""

import os
import sys

import torch
import torch_npu  # noqa: F401

_TILELANG_ROOT = os.environ.get("TILELANG_ASCEND_ROOT")
if _TILELANG_ROOT and os.path.isdir(_TILELANG_ROOT) and _TILELANG_ROOT not in sys.path:
    sys.path.insert(0, _TILELANG_ROOT)

try:
    import tilelang
    import tilelang.language as T

    # Isolate per-worker disk cache to avoid non-atomic params.pkl / auto_gm_idx.json
    # races when multiple DP workers compile concurrently on the same node.
    try:
        if hasattr(tilelang, "cache") and hasattr(tilelang.cache, "set_cache_dir"):
            _tl_base_cache = os.environ.get(
                "TILELANG_CACHE_DIR",
                os.path.join(os.path.expanduser("~"), ".tilelang", "cache"),
            )
            tilelang.cache.set_cache_dir(f"{_tl_base_cache}_pid{os.getpid()}")
    except Exception:
        pass

    os.environ.setdefault("ACL_OP_INIT_MODE", "2")
    _TILELANG_AVAILABLE = True
    PASS_CONFIGS_A5_CV = {
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC: False,
        tilelang.PassConfigKey.TL_ASCEND_AUTO_SYNC_VS: False,
        tilelang.PassConfigKey.TL_ASCEND_MEMORY_PLANNING: False,
    }
except ImportError:
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _TILELANG_AVAILABLE = False
    PASS_CONFIGS_A5_CV = {}


def is_tilelang_recoverssm_available() -> bool:
    return _TILELANG_AVAILABLE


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
        lines.append("    vmaxs(vrq, vrq, 1.0e-30f, pg1, MODE_ZEROING);")
        lines.append("    vmaxs(vrk, vrk, 1.0e-30f, pg1, MODE_ZEROING);")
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


def _make_prim_func(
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
):
    assert T_len in (4, 8) and D == 128 and B > 0 and H > 0 and state_rows_stride >= H * D
    state_total_rows = (num_blocks - 1) * state_rows_stride + H * D if num_blocks > 0 else H * D
    P_M = 16
    total_tasks = B * H
    pairs_total = (total_tasks + 1) // 2
    actual_aic = min(num_aic, pairs_total)
    base_pairs = pairs_total // actual_aic
    rem_pairs = pairs_total % actual_aic
    even_tasks = total_tasks % 2 == 0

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

    @T.prim_func
    def main(
        Q: T.Tensor((1, total_tokens, qkv_H, D), "bfloat16"),
        K: T.Tensor((1, total_tokens, qkv_H, D), "bfloat16"),
        V: T.Tensor((1, total_tokens, qkv_H, D), "bfloat16"),
        RawG: T.Tensor((1, total_tokens, H, D), "bfloat16"),
        RawBeta: T.Tensor((1, total_tokens, H), "bfloat16"),
        A_log: T.Tensor((H,), "float32"),
        DtBias: T.Tensor((H, D), "float32"),
        State: T.Tensor((state_total_rows, D), "float32"),
        CorrCache: T.Tensor((B, H, T_len, D), "float32"),
        KgCache: T.Tensor((B, H, T_len, 2 * D), "bfloat16"),
        Out: T.Tensor((1, total_tokens, H, D), "bfloat16"),
        DecayCache: T.Tensor((B, H, T_len, D), "float32"),
        NormKeyCache: T.Tensor((B, H, T_len, D), "float32"),
        CuSeqlens: T.Tensor((B + 1,), "int32"),
        StateIndices: T.Tensor((B,), "int32"),
        P_ws: T.Tensor((actual_aic * 2, 2, P_M, D), "float32"),
        Y_ws: T.Tensor((actual_aic * 2, 2, P_M, D), "float32"),
        lower_bound: T.float32,
        null_block_id: T.int32,
    ):
        with T.Kernel(actual_aic, is_npu=True) as (cid, vid):
            # Cube buffers: 4-slot L1 State prefetch ring (256 KB) + 2-slot P_l1 (16 KB) = 272 KB / 512 KB L1
            P_l1_0 = T.alloc_L1((P_M, D), "float32")
            P_l1_1 = T.alloc_L1((P_M, D), "float32")
            S_l1_0 = T.alloc_L1((D, D), "float32")
            S_l1_1 = T.alloc_L1((D, D), "float32")
            S_l1_2 = T.alloc_L1((D, D), "float32")
            S_l1_3 = T.alloc_L1((D, D), "float32")
            Y_l0_0 = T.alloc_L0C((P_M, D), "float32")
            Y_l0_1 = T.alloc_L0C((P_M, D), "float32")

            # Per-batch small UB buffers
            a_all_ub = T.alloc_ub((H,), "float32")
            a_exp_all_ub = T.alloc_ub((H,), "float32")
            beta_b_bf = T.alloc_ub((T_len, H), "bfloat16")
            beta_b_f = T.alloc_ub((T_len, H), "float32")
            beta_b_sig = T.alloc_ub((T_len, H), "float32")

            # Double-buffered MTE2 input tiles (total UB ~100 KB / 248 KB)
            q_bf_0 = T.alloc_ub((T_len, D), "bfloat16")
            k_bf_0 = T.alloc_ub((T_len, D), "bfloat16")
            v_bf_0 = T.alloc_ub((T_len, D), "bfloat16")
            g_bf_0 = T.alloc_ub((T_len, D), "bfloat16")
            dt_ub_0 = T.alloc_ub((1, D), "float32")

            q_bf_1 = T.alloc_ub((T_len, D), "bfloat16")
            k_bf_1 = T.alloc_ub((T_len, D), "bfloat16")
            v_bf_1 = T.alloc_ub((T_len, D), "bfloat16")
            g_bf_1 = T.alloc_ub((T_len, D), "bfloat16")
            dt_ub_1 = T.alloc_ub((1, D), "float32")

            kg_bf = T.alloc_ub((T_len, 2 * D), "bfloat16")
            k_out_bf = T.alloc_ub((T_len, D), "bfloat16")
            o_bf = T.alloc_ub((T_len, D), "bfloat16")
            zero_bf = T.alloc_ub((T_len, D), "bfloat16")

            q_f = T.alloc_ub((T_len, D), "float32")
            k_f = T.alloc_ub((T_len, D), "float32")
            q_hat = T.alloc_ub((T_len, D), "float32")
            k_hat = T.alloc_ub((T_len, D), "float32")
            v_f_0 = T.alloc_ub((T_len, D), "float32")
            v_f_1 = T.alloc_ub((T_len, D), "float32")
            g_raw = T.alloc_ub((T_len, D), "float32")
            G_ub = T.alloc_ub((T_len, D), "float32")
            P_ub = T.alloc_ub((P_M, D), "float32")
            Y_ub = T.alloc_ub((P_M, D), "float32")
            c_ub = T.alloc_ub((T_len, D), "float32")
            o_ub = T.alloc_ub((T_len, D), "float32")

            akk_0 = T.alloc_ub((64,), "float32")
            aqk_0 = T.alloc_ub((64,), "float32")
            diag_0 = T.alloc_ub((16,), "float32")
            akk_1 = T.alloc_ub((64,), "float32")
            aqk_1 = T.alloc_ub((64,), "float32")
            diag_1 = T.alloc_ub((16,), "float32")

            beta_cur = T.alloc_ub((16,), "float32")
            s_args = T.alloc_ub((16,), "float32")
            # s_meta[0]=beta_cached_b, s_meta[1]=zero_inited, s_meta[2]=beta_preloaded
            s_meta = T.alloc_ub((16,), "int32")

            # General-B balanced pair range for this AIC (compile-time constant when rem_pairs == 0)
            my_pairs = base_pairs if rem_pairs == 0 else (base_pairs + T.if_then_else(cid < rem_pairs, 1, 0))
            pair_start = (
                cid * base_pairs
                if rem_pairs == 0
                else cid * base_pairs + T.if_then_else(cid < rem_pairs, cid, rem_pairs)
            )

            with T.Scope("C"):
                T.set_flag("FIX", "M", 0)
                T.set_flag("FIX", "M", 1)

                # Prefetch first 4 heads' States (pairs p=0, p=1) into 4-slot L1 ring at t=0
                pt0_0 = 2 * pair_start
                ps0_0 = StateIndices[pt0_0 // H]
                if ps0_0 > null_block_id:
                    r0_0 = ps0_0 * state_rows_stride + (pt0_0 % H) * D
                    T.copy(State[r0_0 : r0_0 + D, 0:D], S_l1_0)

                pt1_0 = pt0_0 + 1
                if even_tasks or pt1_0 < total_tasks:
                    ps1_0 = StateIndices[pt1_0 // H]
                    if ps1_0 > null_block_id:
                        r1_0 = ps1_0 * state_rows_stride + (pt1_0 % H) * D
                        T.copy(State[r1_0 : r1_0 + D, 0:D], S_l1_1)

                if my_pairs > 1:
                    pt0_1 = 2 * (pair_start + 1)
                    ps0_1 = StateIndices[pt0_1 // H]
                    if ps0_1 > null_block_id:
                        r0_1 = ps0_1 * state_rows_stride + (pt0_1 % H) * D
                        T.copy(State[r0_1 : r0_1 + D, 0:D], S_l1_2)

                    pt1_1 = pt0_1 + 1
                    if even_tasks or pt1_1 < total_tasks:
                        ps1_1 = StateIndices[pt1_1 // H]
                        if ps1_1 > null_block_id:
                            r1_1 = ps1_1 * state_rows_stride + (pt1_1 % H) * D
                            T.copy(State[r1_1 : r1_1 + D, 0:D], S_l1_3)

                for p in T.serial(my_pairs):
                    slot = p % 2
                    tid0 = 2 * (pair_start + p)
                    tid1 = tid0 + 1
                    s0 = StateIndices[tid0 // H]
                    valid0 = s0 > null_block_id
                    valid1 = (
                        (StateIndices[tid1 // H] > null_block_id)
                        if even_tasks
                        else T.if_then_else(
                            tid1 < total_tasks,
                            StateIndices[T.min(tid1, total_tasks - 1) // H] > null_block_id,
                            False,
                        )
                    )

                    if slot == 0:
                        T.wait_cross_flag(0, "MTE2")
                    else:
                        T.wait_cross_flag(1, "MTE2")

                    if valid0:
                        T.copy(P_ws[cid * 2, slot, 0:P_M, 0:D], P_l1_0)
                        T.set_flag("MTE2", "MTE1", 0)
                    if valid1:
                        T.copy(P_ws[cid * 2 + 1, slot, 0:P_M, 0:D], P_l1_1)
                        T.set_flag("MTE2", "MTE1", 1)

                    if valid0:
                        T.wait_flag("MTE2", "MTE1", 0)
                        T.wait_flag("FIX", "M", 0)
                        if slot == 0:
                            T.gemm_v0(P_l1_0, S_l1_0, Y_l0_0, transpose_B=True, init=True)
                        else:
                            T.gemm_v0(P_l1_0, S_l1_2, Y_l0_0, transpose_B=True, init=True)
                        T.set_flag("MTE1", "MTE2", 0)
                        T.set_flag("M", "FIX", 0)
                        T.wait_flag("MTE1", "MTE2", 0)

                    if p + 2 < my_pairs:
                        ntid0 = tid0 + 4
                        ns0 = StateIndices[ntid0 // H]
                        if ns0 > null_block_id:
                            nr0 = ns0 * state_rows_stride + (ntid0 % H) * D
                            if slot == 0:
                                T.copy(State[nr0 : nr0 + D, 0:D], S_l1_0)
                            else:
                                T.copy(State[nr0 : nr0 + D, 0:D], S_l1_2)

                    if valid0:
                        T.wait_flag("M", "FIX", 0)
                        T.copy(Y_l0_0, Y_ws[cid * 2, slot, 0:P_M, 0:D])
                        T.set_flag("FIX", "M", 0)

                    if valid1:
                        T.wait_flag("MTE2", "MTE1", 1)
                        T.wait_flag("FIX", "M", 1)
                        if slot == 0:
                            T.gemm_v0(P_l1_1, S_l1_1, Y_l0_1, transpose_B=True, init=True)
                        else:
                            T.gemm_v0(P_l1_1, S_l1_3, Y_l0_1, transpose_B=True, init=True)
                        T.set_flag("MTE1", "MTE2", 1)
                        T.set_flag("M", "FIX", 1)
                        T.wait_flag("MTE1", "MTE2", 1)

                    if p + 2 < my_pairs:
                        ntid1 = tid1 + 4
                        if even_tasks or ntid1 < total_tasks:
                            ns1 = StateIndices[ntid1 // H]
                            if ns1 > null_block_id:
                                nr1 = ns1 * state_rows_stride + (ntid1 % H) * D
                                if slot == 0:
                                    T.copy(State[nr1 : nr1 + D, 0:D], S_l1_1)
                                else:
                                    T.copy(State[nr1 : nr1 + D, 0:D], S_l1_3)

                    if valid1:
                        T.wait_flag("M", "FIX", 1)
                        T.copy(Y_l0_1, Y_ws[cid * 2 + 1, slot, 0:P_M, 0:D])
                        T.set_flag("FIX", "M", 1)

                    if slot == 0:
                        T.set_cross_flag("FIX", 2)
                    else:
                        T.set_cross_flag("FIX", 3)

                T.wait_flag("FIX", "M", 0)
                T.wait_flag("FIX", "M", 1)

            with T.Scope("V"):
                # Keep-alive touches for UB tiles referenced only inside T._src_code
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
                s_meta[0] = T.int32(-1)  # beta_cached_b
                s_meta[1] = T.int32(0)  # zero_inited
                s_meta[2] = T.int32(0)  # beta_preloaded

                T.copy(A_log[0:H], a_all_ub)
                T.set_flag("MTE2", "V", 3)

                if T_len < 8:
                    T.tile.fill(P_ub, T.float32(0.0))

                # Initialize all loop-carried flags cleanly so ANY mix of valid/null/oob tasks is balanced
                T.set_flag("V", "MTE2", 0)
                T.set_flag("V", "MTE2", 2)
                T.set_flag("V", "MTE2", 1)
                T.set_flag("MTE3", "V", 0)
                T.set_flag("MTE3", "V", 1)
                T.set_flag("MTE3", "V", 2)
                if write_decay or write_norm_k:
                    T.set_flag("MTE3", "V", 3)
                T.set_flag("S", "V", 3)
                T.set_flag("S", "V", 4)

                # Preload p=0 inputs & initial batch RawBeta (if p=0 is valid)
                tid_init = 2 * pair_start + vid
                if even_tasks or tid_init < total_tasks:
                    b_init = tid_init // H
                    h_init = tid_init % H
                    s_init = StateIndices[b_init]
                    if s_init > null_block_id:
                        bos_init = CuSeqlens[b_init]
                        qlen_init = CuSeqlens[b_init + 1] - bos_init

                        T.wait_flag("V", "MTE2", 0)
                        T.copy(DtBias[h_init : h_init + 1, 0:D], dt_ub_0)
                        if qlen_init == T_len:
                            T.copy(Q[0, bos_init : bos_init + T_len, h_init, 0:D], q_bf_0)
                            T.copy(K[0, bos_init : bos_init + T_len, h_init + k_head_off, 0:D], k_bf_0)
                            T.copy(V[0, bos_init : bos_init + T_len, h_init + v_head_off, 0:D], v_bf_0)
                            T.copy(RawG[0, bos_init : bos_init + T_len, h_init, 0:D], g_bf_0)
                        else:
                            T.tile.clear(q_bf_0)
                            T.tile.clear(k_bf_0)
                            T.tile.clear(v_bf_0)
                            T.tile.clear(g_bf_0)
                            T.set_flag("V", "MTE2", 5)
                            T.wait_flag("V", "MTE2", 5)
                            for t in T.serial(T_len):
                                if t < qlen_init:
                                    T.copy(Q[0, bos_init + t, h_init, 0:D], q_bf_0[t, 0:D])
                                    T.copy(K[0, bos_init + t, h_init + k_head_off, 0:D], k_bf_0[t, 0:D])
                                    T.copy(V[0, bos_init + t, h_init + v_head_off, 0:D], v_bf_0[t, 0:D])
                                    T.copy(RawG[0, bos_init + t, h_init, 0:D], g_bf_0[t, 0:D])
                        T.set_flag("MTE2", "V", 0)

                        if qlen_init == T_len:
                            T.copy(RawBeta[0, bos_init : bos_init + T_len, 0:H], beta_b_bf)
                        else:
                            T.tile.clear(beta_b_bf)
                            T.set_flag("V", "MTE2", 5)
                            T.wait_flag("V", "MTE2", 5)
                            for t in T.serial(T_len):
                                if t < qlen_init:
                                    T.copy(RawBeta[0, bos_init + t, 0:H], beta_b_bf[t, 0:H])
                        T.set_flag("MTE2", "V", 4)
                        s_meta[0] = b_init
                        s_meta[2] = T.int32(1)

                T.wait_flag("MTE2", "V", 3)
                T.tile.exp(a_exp_all_ub, a_all_ub)
                T.set_flag("V", "S", 0)
                T.wait_flag("V", "S", 0)

                for step in T.serial(my_pairs + 1):
                    # Stage 1: preprocess `step` -> Cube wakeup + prefetch `step + 1`
                    if step < my_pairs:
                        cur_slot = step % 2
                        cur_tid = 2 * (pair_start + step) + vid
                        cur_in_bounds = True if even_tasks else (cur_tid < total_tasks)
                        if cur_in_bounds:
                            cb = cur_tid // H
                            ch = cur_tid % H
                            cs_idx = StateIndices[cb]
                            cbos = CuSeqlens[cb]
                            cqlen = CuSeqlens[cb + 1] - cbos

                            if cs_idx > null_block_id:
                                s_args[0] = a_exp_all_ub[ch]

                                if cur_slot == 0:
                                    T.wait_flag("MTE2", "V", 0)
                                    T.wait_flag("MTE3", "V", 0)
                                    T._src_code(CODE_A_0)
                                    T.set_flag("V", "MTE3", 0)
                                    T.tile.cast(q_f, q_bf_0, "CAST_NONE", T_len * D)
                                    T.tile.cast(k_f, k_bf_0, "CAST_NONE", T_len * D)
                                    T.wait_flag("S", "V", 3)
                                    T.tile.cast(v_f_0, v_bf_0, "CAST_NONE", T_len * D)
                                    T.tile.cast(g_raw, g_bf_0, "CAST_NONE", T_len * D)
                                else:
                                    T.wait_flag("MTE2", "V", 2)
                                    T.wait_flag("MTE3", "V", 0)
                                    T._src_code(CODE_A_1)
                                    T.set_flag("V", "MTE3", 0)
                                    T.tile.cast(q_f, q_bf_1, "CAST_NONE", T_len * D)
                                    T.tile.cast(k_f, k_bf_1, "CAST_NONE", T_len * D)
                                    T.wait_flag("S", "V", 4)
                                    T.tile.cast(v_f_1, v_bf_1, "CAST_NONE", T_len * D)
                                    T.tile.cast(g_raw, g_bf_1, "CAST_NONE", T_len * D)

                                # Store KgCache (full K+G when store_raw_gate=True, or K-only when False)
                                T.wait_flag("V", "MTE3", 0)
                                if store_raw_gate:
                                    if cqlen == T_len:
                                        T.copy(kg_bf, KgCache[cb, ch, 0:T_len, 0 : 2 * D])
                                    else:
                                        for t in T.serial(T_len):
                                            if t < cqlen:
                                                T.copy(kg_bf[t, 0 : 2 * D], KgCache[cb, ch, t, 0 : 2 * D])
                                else:
                                    if cqlen == T_len:
                                        T.copy(k_out_bf, KgCache[cb, ch, 0:T_len, 0:D])
                                    else:
                                        for t in T.serial(T_len):
                                            if t < cqlen:
                                                T.copy(k_out_bf[t, 0:D], KgCache[cb, ch, t, 0:D])
                                T.set_flag("MTE3", "V", 0)

                        # Prefetch NEXT step (`step + 1`) inputs into the alternate UB buffer
                        # (Runs regardless of whether `step` was valid/null to keep buf 0/1 flags balanced!)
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
                                        T.wait_flag("V", "MTE2", 2)
                                        T.copy(DtBias[nh : nh + 1, 0:D], dt_ub_1)
                                        if nqlen == T_len:
                                            T.copy(Q[0, nbos : nbos + T_len, nh, 0:D], q_bf_1)
                                            T.copy(K[0, nbos : nbos + T_len, nh + k_head_off, 0:D], k_bf_1)
                                            T.copy(V[0, nbos : nbos + T_len, nh + v_head_off, 0:D], v_bf_1)
                                            T.copy(RawG[0, nbos : nbos + T_len, nh, 0:D], g_bf_1)
                                        else:
                                            T.tile.clear(q_bf_1)
                                            T.tile.clear(k_bf_1)
                                            T.tile.clear(v_bf_1)
                                            T.tile.clear(g_bf_1)
                                            T.set_flag("V", "MTE2", 5)
                                            T.wait_flag("V", "MTE2", 5)
                                            for t in T.serial(T_len):
                                                if t < nqlen:
                                                    T.copy(Q[0, nbos + t, nh, 0:D], q_bf_1[t, 0:D])
                                                    T.copy(K[0, nbos + t, nh + k_head_off, 0:D], k_bf_1[t, 0:D])
                                                    T.copy(V[0, nbos + t, nh + v_head_off, 0:D], v_bf_1[t, 0:D])
                                                    T.copy(RawG[0, nbos + t, nh, 0:D], g_bf_1[t, 0:D])
                                        T.set_flag("MTE2", "V", 2)
                                    else:
                                        T.wait_flag("V", "MTE2", 0)
                                        T.copy(DtBias[nh : nh + 1, 0:D], dt_ub_0)
                                        if nqlen == T_len:
                                            T.copy(Q[0, nbos : nbos + T_len, nh, 0:D], q_bf_0)
                                            T.copy(K[0, nbos : nbos + T_len, nh + k_head_off, 0:D], k_bf_0)
                                            T.copy(V[0, nbos : nbos + T_len, nh + v_head_off, 0:D], v_bf_0)
                                            T.copy(RawG[0, nbos : nbos + T_len, nh, 0:D], g_bf_0)
                                        else:
                                            T.tile.clear(q_bf_0)
                                            T.tile.clear(k_bf_0)
                                            T.tile.clear(v_bf_0)
                                            T.tile.clear(g_bf_0)
                                            T.set_flag("V", "MTE2", 5)
                                            T.wait_flag("V", "MTE2", 5)
                                            for t in T.serial(T_len):
                                                if t < nqlen:
                                                    T.copy(Q[0, nbos + t, nh, 0:D], q_bf_0[t, 0:D])
                                                    T.copy(K[0, nbos + t, nh + k_head_off, 0:D], k_bf_0[t, 0:D])
                                                    T.copy(V[0, nbos + t, nh + v_head_off, 0:D], v_bf_0[t, 0:D])
                                                    T.copy(RawG[0, nbos + t, nh, 0:D], g_bf_0[t, 0:D])
                                        T.set_flag("MTE2", "V", 0)

                        # Finish Stage 1 preprocess + Cube wakeup (or null zero-out + Cube wakeup)
                        if cur_in_bounds:
                            cb = cur_tid // H
                            ch = cur_tid % H
                            cs_idx = StateIndices[cb]
                            cbos = CuSeqlens[cb]
                            cqlen = CuSeqlens[cb + 1] - cbos
                            if cs_idx > null_block_id:
                                T.wait_flag("MTE3", "V", 1)
                                if write_decay or write_norm_k:
                                    T.wait_flag("MTE3", "V", 3)
                                if cur_slot == 0:
                                    T._src_code(CODE_NB_0)
                                    T.set_flag("V", "MTE2", 0)
                                else:
                                    T._src_code(CODE_NB_1)
                                    T.set_flag("V", "MTE2", 2)

                                # Store P_ub -> P_ws and wake Cube IMMEDIATELY!
                                T.set_flag("V", "MTE3", 1)
                                T.wait_flag("V", "MTE3", 1)
                                T.copy(P_ub, P_ws[cid * 2 + vid, cur_slot, 0:P_M, 0:D])
                                T.set_flag("MTE3", "V", 1)
                                if cur_slot == 0:
                                    T.set_cross_flag("MTE3", 0)
                                else:
                                    T.set_cross_flag("MTE3", 1)

                                # Optional PR #1 Ascend-950 FP32 decay_cache & normalized_key_cache stores
                                # (issued AFTER Cube wakeup -> overlapped 100% with Cube GEMM!)
                                if write_decay or write_norm_k:
                                    if write_decay:
                                        if cqlen == T_len:
                                            T.copy(G_ub, DecayCache[cb, ch, 0:T_len, 0:D])
                                        else:
                                            for t in T.serial(T_len):
                                                if t < cqlen:
                                                    T.copy(G_ub[t, 0:D], DecayCache[cb, ch, t, 0:D])
                                    if write_norm_k:
                                        if cqlen == T_len:
                                            T.copy(k_hat, NormKeyCache[cb, ch, 0:T_len, 0:D])
                                        else:
                                            for t in T.serial(T_len):
                                                if t < cqlen:
                                                    T.copy(k_hat[t, 0:D], NormKeyCache[cb, ch, t, 0:D])
                                    T.set_flag("MTE3", "V", 3)
                            else:
                                # Null block: wake Cube & zero Out[cbos:ceos, ch]
                                if cur_slot == 0:
                                    T.set_cross_flag("MTE3", 0)
                                else:
                                    T.set_cross_flag("MTE3", 1)
                                if s_meta[1] == T.int32(0):
                                    T.tile.clear(zero_bf)
                                    T.set_flag("V", "MTE3", 4)
                                    T.wait_flag("V", "MTE3", 4)
                                    s_meta[1] = T.int32(1)
                                if cqlen == T_len:
                                    T.copy(zero_bf, Out[0, cbos : cbos + T_len, ch, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < cqlen:
                                            T.copy(zero_bf[t, 0:D], Out[0, cbos + t, ch, 0:D])
                        else:
                            # OOB odd-task tail: wake Cube so CV cross-flags stay locked
                            if cur_slot == 0:
                                T.set_cross_flag("MTE3", 0)
                            else:
                                T.set_cross_flag("MTE3", 1)

                    if step == 0:
                        if s_meta[2] == T.int32(1):
                            T.wait_flag("MTE2", "V", 4)
                            T.tile.cast(beta_b_f, beta_b_bf, "CAST_NONE", T_len * H)
                            T.tile.sigmoid(beta_b_sig, beta_b_f)

                    # Stage 2: consume Cube result for `prev_p = step - 1` -> CorrCache & Out
                    if step > 0:
                        prev_p = step - 1
                        prev_slot = prev_p % 2
                        prev_tid = 2 * (pair_start + prev_p) + vid

                        if prev_slot == 0:
                            T.wait_cross_flag(2, "MTE2")
                        else:
                            T.wait_cross_flag(3, "MTE2")

                        if even_tasks or prev_tid < total_tasks:
                            pb = prev_tid // H
                            ph = prev_tid % H
                            ps_idx = StateIndices[pb]
                            if ps_idx > null_block_id:
                                pbos = CuSeqlens[pb]
                                pqlen = CuSeqlens[pb + 1] - pbos

                                T.wait_flag("V", "MTE2", 1)
                                T.copy(Y_ws[cid * 2 + vid, prev_slot, 0:P_M, 0:D], Y_ub)
                                T.set_flag("MTE2", "V", 1)
                                T.wait_flag("MTE2", "V", 1)
                                T.wait_flag("MTE3", "V", 2)

                                if prev_slot == 0:
                                    T.wait_flag("V", "S", 3)
                                else:
                                    T.wait_flag("V", "S", 4)

                                # Lazy per-batch RawBeta reload (triggers ONLY on batch boundary crossing!)
                                if s_meta[0] != pb:
                                    T.set_flag("V", "MTE2", 4)
                                    T.wait_flag("V", "MTE2", 4)
                                    if pqlen == T_len:
                                        T.copy(RawBeta[0, pbos : pbos + T_len, 0:H], beta_b_bf)
                                    else:
                                        T.tile.clear(beta_b_bf)
                                        T.set_flag("V", "MTE2", 5)
                                        T.wait_flag("V", "MTE2", 5)
                                        for t in T.serial(T_len):
                                            if t < pqlen:
                                                T.copy(RawBeta[0, pbos + t, 0:H], beta_b_bf[t, 0:H])
                                    T.set_flag("MTE2", "V", 4)
                                    T.wait_flag("MTE2", "V", 4)
                                    T.tile.cast(beta_b_f, beta_b_bf, "CAST_NONE", T_len * H)
                                    T.tile.sigmoid(beta_b_sig, beta_b_f)
                                    T.set_flag("V", "S", 0)
                                    T.wait_flag("V", "S", 0)
                                    s_meta[0] = pb

                                for t in T.serial(T_len):
                                    if t < pqlen:
                                        beta_cur[t] = beta_b_sig[t, ph]
                                    else:
                                        beta_cur[t] = T.float32(0.0)

                                if prev_slot == 0:
                                    T._src_code(CODE_E_0)
                                    T.set_flag("S", "V", 3)
                                else:
                                    T._src_code(CODE_E_1)
                                    T.set_flag("S", "V", 4)
                                T.set_flag("V", "MTE2", 1)

                                T.set_flag("V", "MTE3", 2)
                                T.tile.cast(o_bf, o_ub, "CAST_RINT", T_len * D)
                                T.set_flag("V", "MTE3", 3)

                                T.wait_flag("V", "MTE3", 2)
                                if pqlen == T_len:
                                    T.copy(c_ub, CorrCache[pb, ph, 0:T_len, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < pqlen:
                                            T.copy(c_ub[t, 0:D], CorrCache[pb, ph, t, 0:D])

                                T.wait_flag("V", "MTE3", 3)
                                if pqlen == T_len:
                                    T.copy(o_bf, Out[0, pbos : pbos + T_len, ph, 0:D])
                                else:
                                    for t in T.serial(T_len):
                                        if t < pqlen:
                                            T.copy(o_bf[t, 0:D], Out[0, pbos + t, ph, 0:D])
                                T.set_flag("MTE3", "V", 2)

                    # Intra-window Gram for `step` (overlapped with Cube GEMM of `step`)
                    if step < my_pairs:
                        cur_slot_g = step % 2
                        cur_tid_g = 2 * (pair_start + step) + vid
                        if even_tasks or cur_tid_g < total_tasks:
                            if StateIndices[cur_tid_g // H] > null_block_id:
                                if cur_slot_g == 0:
                                    T._src_code(CODE_D_0)
                                    T.set_flag("V", "S", 3)
                                else:
                                    T._src_code(CODE_D_1)
                                    T.set_flag("V", "S", 4)

                T.wait_flag("V", "MTE2", 0)
                T.wait_flag("V", "MTE2", 2)
                T.wait_flag("V", "MTE2", 1)
                T.wait_flag("MTE3", "V", 0)
                T.wait_flag("MTE3", "V", 1)
                T.wait_flag("MTE3", "V", 2)
                if write_decay or write_norm_k:
                    T.wait_flag("MTE3", "V", 3)
                T.wait_flag("S", "V", 3)
                T.wait_flag("S", "V", 4)

    return main


_KERNEL_CACHE = {}
_WS_CACHE = {}


def get_compiled_kernel(
    B: int,
    T_len: int,
    total_tokens: int,
    H: int,
    D: int,
    num_blocks: int,
    state_rows_stride: int,
    use_lower_bound: bool,
    write_decay: bool = False,
    write_norm_k: bool = False,
    store_raw_gate: bool = True,
    num_aic: int = 32,
    packed_qkv: bool = False,
):
    key = (
        B,
        T_len,
        total_tokens,
        H,
        D,
        num_blocks,
        state_rows_stride,
        bool(use_lower_bound),
        bool(write_decay),
        bool(write_norm_k),
        bool(store_raw_gate),
        num_aic,
        bool(packed_qkv),
    )
    ker = _KERNEL_CACHE.get(key)
    if ker is None:
        prim = _make_prim_func(
            B,
            T_len,
            total_tokens,
            H,
            D,
            num_blocks,
            state_rows_stride,
            bool(use_lower_bound),
            bool(write_decay),
            bool(write_norm_k),
            bool(store_raw_gate),
            num_aic,
            bool(packed_qkv),
        )
        ker = tilelang.compile(
            prim,
            out_idx=[],
            target="pto",
            pass_configs=PASS_CONFIGS_A5_CV,
        )
        src = ker.get_kernel_source()
        if "set_flag(PIPE_V, PIPE_V" in src:
            raise RuntimeError("Illegal set_flag(PIPE_V, PIPE_V) detected in generated A5 PTO source!")
        _KERNEL_CACHE[key] = ker
    return ker


def _get_workspaces(device: torch.device, actual_aic: int, num_aic: int = 32, D: int = 128):
    alloc_aic = max(actual_aic, num_aic)
    key = (device, alloc_aic, D)
    ws = _WS_CACHE.get(key)
    if ws is None:
        P_ws = torch.empty((alloc_aic * 2, 2, 16, D), dtype=torch.float32, device=device)
        Y_ws = torch.empty((alloc_aic * 2, 2, 16, D), dtype=torch.float32, device=device)
        ws = (P_ws, Y_ws)
        _WS_CACHE[key] = ws
    return ws[0][: actual_aic * 2], ws[1][: actual_aic * 2]


def can_use_kda_recoverssm_tl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_aic: int = 32,
) -> bool:
    """Fast eligibility predicate for PR #1 fallback routing (general-B: any B >= 1)."""
    if not _TILELANG_AVAILABLE:
        return False
    if q.ndim != 4 or q.shape[0] != 1:
        return False
    if spec_query_len not in (4, 8):
        return False
    _, total_tokens, H, D = q.shape
    if D != 128 or total_tokens == 0 or H <= 0 or v.shape[-1] != 128:
        return False
    B = state_indices.shape[0]
    if B <= 0 or num_aic <= 0:
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, raw_g, raw_beta, kg_cache)):
        return False
    if any(t.dtype != torch.float32 for t in (A_log, dt_bias, checkpoint_state, correction_cache)):
        return False
    if (
        checkpoint_state.ndim != 4
        or checkpoint_state.shape[0] <= 0
        or checkpoint_state.shape[1] != H
        or checkpoint_state.shape[2] != D
        or checkpoint_state.shape[3] != D
    ):
        return False
    st_strides = checkpoint_state.stride()
    if (
        st_strides[3] != 1
        or st_strides[2] != D
        or st_strides[1] != D * D
        or st_strides[0] < H * D * D
        or (st_strides[0] % D) != 0
    ):
        return False
    # TileLang PTO generates int32 element-offset arithmetic for State[row, D];
    # guard against int32 overflow on large shared-slab pools (e.g. HiSparse).
    if (checkpoint_state.shape[0] - 1) * st_strides[0] + H * D * D >= (1 << 31):
        return False
    if out is not None:
        if out.dtype != torch.bfloat16 or out.shape != v.shape or not out.is_contiguous():
            return False
    if correction_cache.shape[0] < B or kg_cache.shape[0] < B:
        return False
    if not correction_cache[:B].is_contiguous() or not kg_cache[:B].is_contiguous():
        return False
    if decay_cache is not None:
        if decay_cache.dtype != torch.float32 or decay_cache.shape[0] < B or not decay_cache[:B].is_contiguous():
            return False
    if normalized_key_cache is not None:
        if (
            decay_cache is None
            or normalized_key_cache.dtype != torch.float32
            or normalized_key_cache.shape[0] < B
            or not normalized_key_cache[:B].is_contiguous()
        ):
            return False
    return True


def _try_pack_qkv_view(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor | None:
    """Detect zero-copy views from contiguous `mixed_qkv.chunk(3, dim=-1)` ([N, 3*H*D]).

    When `kimi_kda.py` slices `mixed_spec.chunk(3, dim=-1)` after packed/unpacked
    causal_conv1d, `q/k/v` are three non-contiguous views into the same contiguous
    `[total_tokens, 3*H, D]` buffer. Reconstructing that single contiguous view
    eliminates 3x `SliceAiCore` `.contiguous()` copies per KDA layer (207 ops/step).
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or q.shape[0] != 1:
        return None
    if k.shape != q.shape or v.shape != q.shape:
        return None
    _, total_tokens, H, D = q.shape
    expected_tok_stride = 3 * H * D
    for t in (q, k, v):
        if t.stride(3) != 1 or t.stride(2) != D:
            return None
        if total_tokens > 1 and t.stride(1) != expected_tok_stride:
            return None
    base_ptr = q.untyped_storage().data_ptr()
    if k.untyped_storage().data_ptr() != base_ptr or v.untyped_storage().data_ptr() != base_ptr:
        return None
    q_off = q.storage_offset()
    if k.storage_offset() != q_off + H * D or v.storage_offset() != q_off + 2 * H * D:
        return None
    return torch.as_strided(
        q,
        size=(1, total_tokens, 3 * H, D),
        stride=(total_tokens * expected_tok_stride, expected_tok_stride, D, 1),
        storage_offset=q_off,
    )


def kda_recoverssm_verify_tl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
    checkpoint_state: torch.Tensor,
    correction_cache: torch.Tensor,
    kg_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    out: torch.Tensor | None = None,
    decay_cache: torch.Tensor | None = None,
    normalized_key_cache: torch.Tensor | None = None,
    *,
    store_raw_gate: bool = True,
    null_block_id: int = -1,
    num_aic: int = 32,
) -> torch.Tensor:
    """Drop-in TileLang-Ascend CV replacement for PR #1 `kda_recoverssm_verify` (any B >= 1)."""
    assert q.ndim == 4 and q.shape[0] == 1
    total_tokens, H, D = q.shape[1], q.shape[2], q.shape[3]
    B = state_indices.shape[0]
    num_blocks = checkpoint_state.shape[0]

    if normalized_key_cache is not None and decay_cache is None:
        raise ValueError("RecoverSSM normalized keys require the decay record")

    if out is None:
        out = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    if total_tokens == 0:
        return out

    use_lb = lower_bound is not None
    lb_val = float(lower_bound) if use_lb else 0.0
    write_decay = decay_cache is not None
    write_norm_k = normalized_key_cache is not None
    # Match PR #1 line 822: STORE_RAW_GATE = store_raw_gate or decay_cache is None
    eff_store_raw_gate = bool(store_raw_gate or (decay_cache is None))

    # Zero-copy contiguous slices for record_capacity >= B
    corr_view = correction_cache[:B]
    kg_view = kg_cache[:B]
    decay_view = decay_cache[:B] if write_decay else corr_view
    nk_view = normalized_key_cache[:B] if write_norm_k else corr_view

    packed_view = _try_pack_qkv_view(q, k, v)
    packed_qkv = packed_view is not None
    if packed_qkv:
        q_c = k_c = v_c = packed_view
    else:
        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()
    g_c = raw_g.contiguous()
    beta_c = raw_beta.contiguous()
    A_c = A_log.contiguous()
    dt_2d = dt_bias.reshape(H, D).contiguous()
    state_rows_stride = checkpoint_state.stride(0) // D
    state_total_rows = (num_blocks - 1) * state_rows_stride + H * D if num_blocks > 0 else H * D
    state_c = torch.as_strided(
        checkpoint_state,
        size=(state_total_rows, D),
        stride=(D, 1),
        storage_offset=checkpoint_state.storage_offset(),
    )
    cu_c = query_start_loc.to(torch.int32).contiguous()
    si_c = state_indices.to(torch.int32).contiguous()

    ker = get_compiled_kernel(
        B=B,
        T_len=spec_query_len,
        total_tokens=total_tokens,
        H=H,
        D=D,
        num_blocks=num_blocks,
        state_rows_stride=state_rows_stride,
        use_lower_bound=use_lb,
        write_decay=write_decay,
        write_norm_k=write_norm_k,
        store_raw_gate=eff_store_raw_gate,
        num_aic=num_aic,
        packed_qkv=packed_qkv,
    )
    pairs_total = (B * H + 1) // 2
    actual_aic = min(num_aic, pairs_total)
    P_ws, Y_ws = _get_workspaces(q_c.device, actual_aic=actual_aic, num_aic=num_aic, D=D)

    ker(
        q_c,
        k_c,
        v_c,
        g_c,
        beta_c,
        A_c,
        dt_2d,
        state_c,
        corr_view,
        kg_view,
        out,
        decay_view,
        nk_view,
        cu_c,
        si_c,
        P_ws,
        Y_ws,
        lb_val,
        int(null_block_id),
    )
    return out
