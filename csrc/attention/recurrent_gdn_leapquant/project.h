// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "kernel_operator.h"
#include "decode.h"

namespace GdnReplay {
using namespace AscendC::Reg;
constexpr CastTrait UNPACK_INT = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                  AscendC::RoundMode::CAST_ROUND};
using Vec = RegTensor<float>;
constexpr uint32_t LANES = 64;
static_assert(DIM == 2 * LANES);
constexpr CastTrait WIDEN = {RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};
constexpr CastTrait ODD = {RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_NONE};
constexpr CastTrait ROUND_BF16 = {RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

// One workspace per (token, value head). All MTE endpoints are block aligned.
// Only the two residual projections are staged, never a dense FP32 matrix.
struct alignas(BLOCK) ProjectionScratch {
    int8_t codes[CODE_BYTES];
    float smooth[DIM], scale[DIM * 2];
    half left[DIM * RANK], right[DIM * RANK];
    float d[WINDOW * DIM], keys[WINDOW * DIM], gates[WINDOW];
    bfloat16_t q[DIM], k[DIM], v[DIM];
    uint8_t a[BLOCK], b[BLOCK];
    float sk[DIM], sq[DIM], key[DIM], update[DIM];
    float logGate[BLOCK / sizeof(float)];
    bfloat16_t out[DIM];
};


__simd_callee__ inline void LoadBf16(Vec &v, __ubuf__ bfloat16_t *src, MaskReg &m)
{
    RegTensor<bfloat16_t> x;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(x, src);
    Cast<float, bfloat16_t, WIDEN>(v, x, m);
}

__simd_callee__ inline void LoadCodes(Vec &v, __ubuf__ int8_t *src, MaskReg &m)
{
    RegTensor<int8_t> c;
    RegTensor<half> h;
    LoadAlign<int8_t, LoadDist::DIST_UNPACK4_B8>(c, src);
    MaskReg m16 = CreateMask<half, MaskPattern::ALL>();
    Cast<half, int8_t, WIDEN>(h, c, m16);
    Cast<float, half, WIDEN>(v, h, m);
}

__simd_callee__ inline void LoadRow(Vec &a, Vec &b, __ubuf__ int8_t *code, MaskReg &m)
{
        LoadCodes(a, code, m);
        LoadCodes(b, code + LANES, m);
}

__simd_callee__ inline void Dot(Vec &result, Vec &a, Vec &b, Vec &x, Vec &y, MaskReg &m)
{
    Vec product;
    Mul(product, a, x, m);
    MulAddDst(product, b, y, m);
    ReduceSum(result, product, m);
}

__simd_callee__ inline void Normalize(Vec &inv, Vec &lo, Vec &hi, __ubuf__ bfloat16_t *src, MaskReg &m)
{
    LoadBf16(lo, src, m);
    LoadBf16(hi, src + LANES, m);
    Vec norm, one;
    Dot(norm, lo, hi, lo, hi, m);
    Duplicate(norm, norm, m);
    Adds(norm, norm, 1.e-6f, m);
    Sqrt(norm, norm, m);
    Duplicate(one, 1.f, m);
    Div(inv, one, norm, m);
    Mul(lo, lo, inv, m);
    Mul(hi, hi, inv, m);
}

__simd_callee__ inline void TiledColumns(Vec (&cols)[RANK], __ubuf__ half *p, MaskReg &m)
{
#pragma unroll
    for (uint16_t j = 0; j < RANK; ++j) {
        RegTensor<half> h;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(h, p + j * LANES);
        Cast<float, half, WIDEN>(cols[j], h, m);
    }
}

__simd_callee__ inline void Coefficients(Vec (&ck)[RANK], Vec (&cq)[RANK], __ubuf__ ProjectionScratch *s,
                                         Vec &k0, Vec &k1, Vec &q0, Vec &q1, MaskReg &m)
{
    Vec lo[RANK], hi[RANK];
        TiledColumns(lo, s->right, m);
        TiledColumns(hi, s->right + LANES * RANK, m);
#pragma unroll
    for (uint16_t r = 0; r < RANK; ++r) {
        Dot(ck[r], lo[r], hi[r], k0, k1, m);
        Dot(cq[r], lo[r], hi[r], q0, q1, m);
    }
}

template<bool RAW>
__simd_callee__ inline void Gate(Vec &g, Vec &beta, __ubuf__ ProjectionScratch *s, float logA, float bias, MaskReg &m)
{
    if constexpr (RAW) {
        RegTensor<bfloat16_t> a, b;
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(a, (__ubuf__ bfloat16_t *)s->a);
        LoadAlign<bfloat16_t, LoadDist::DIST_BRC_B16>(b, (__ubuf__ bfloat16_t *)s->b);
        Cast<float, bfloat16_t, WIDEN>(g, a, m);
        Cast<float, bfloat16_t, WIDEN>(beta, b, m);
        Vec expA, one, x;
        Duplicate(expA, logA, m);
        Exp(expA, expA, m);
        // softplus(x) = max(x,0) + log(1 + exp(-abs(x))).
        Adds(g, g, bias, m);
        Maxs(x, g, 0.f, m);
        Abs(g, g, m);
        Muls(g, g, -1.f, m);
        Exp(g, g, m);
        Adds(g, g, 1.f, m);
        Ln(g, g, m);
        Add(g, g, x, m);
        Mul(g, g, expA, m);
        Muls(g, g, -1.f, m);
        Muls(beta, beta, -1.f, m);
        Exp(beta, beta, m);
        Adds(beta, beta, 1.f, m);
        Duplicate(one, 1.f, m);
        Div(beta, one, beta, m);
        // Preserve the BF16 sigmoid rounding of the standalone gating op.
        Cast<bfloat16_t, float, ROUND_BF16>(b, beta, m);
        Cast<float, bfloat16_t, WIDEN>(beta, b, m);
    } else {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(g, (__ubuf__ float *)s->a);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(beta, (__ubuf__ float *)s->b);
    }
}

template<bool RAW>
__simd_vf__ inline void Project(__ubuf__ ProjectionScratch *s, uint16_t pos, float logA, float bias,
                                __ubuf__ int32_t *y, uint32_t kh)
{
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    Vec k0, k1, q0, q1;
    Vec ik, iq;
    Normalize(ik, k0, k1, s->k, m);
    Normalize(iq, q0, q1, s->q, m);
    StoreAlign(s->key, k0, m);
    StoreAlign(s->key + LANES, k1, m);

    // Traverse newest first. Accumulate log decays *after* the record
    // being projected, so even a gate of -1000 needs no division.
    Vec dk0, dk1, dq0, dq1, suffix;
    Duplicate(dk0, 0.f, m);
    Duplicate(dk1, 0.f, m);
    Duplicate(dq0, 0.f, m);
    Duplicate(dq1, 0.f, m);
    Duplicate(suffix, 0.f, m);
    for (uint16_t t = 0; t < pos; ++t) {
        uint16_t j = pos - 1 - t;
        Vec lo, hi, a, b, weight, gate;
        LoadAlign(lo, s->keys + j * DIM);
        LoadAlign(hi, s->keys + j * DIM + LANES);
        Dot(a, lo, hi, k0, k1, m);
        Dot(b, lo, hi, q0, q1, m);
        Exp(weight, suffix, m);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(gate, s->gates + j);
        Add(suffix, suffix, gate, m);
        Duplicate(a, a, m);
        Duplicate(b, b, m);
        Mul(a, a, weight, m);
        Mul(b, b, weight, m);
        LoadAlign(lo, s->d + j * DIM);
        LoadAlign(hi, s->d + j * DIM + LANES);
        MulAddDst(dk0, lo, a, m);
        MulAddDst(dk1, hi, a, m);
        MulAddDst(dq0, lo, b, m);
        MulAddDst(dq1, hi, b, m);
    }
    Vec qk, alpha, beta;
    Dot(qk, k0, k1, q0, q1, m);
    Duplicate(qk, qk, m);
    Gate<RAW>(alpha, beta, s, logA, bias, m);
    MaskReg first = CreateMask<float, MaskPattern::VL1>();
    StoreAlign(s->logGate, alpha, first);
    Exp(alpha, alpha, m);
    Exp(suffix, suffix, m);
    // Apply scale and low-rank correction at the point of use. Keep only
    // the two residual projections in UB, with one store-to-load fence.
    Vec ck[RANK], cq[RANK];
    Coefficients(ck, cq, s, k0, k1, q0, q1, m);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
#pragma unroll
    for (uint16_t i = 0; i < DIM; i += LANES) {
        Vec sk, sq, scale, cols[RANK];
            TiledColumns(cols, s->left + i * RANK, m);
            // Fixpipe stores [block, term, Q or K, 3 * DIM]. Fold each pair
            // in FP32 before applying that half-row's residual scale.
            Duplicate(sq, 0.f, m);
            Duplicate(sk, 0.f, m);
#pragma unroll
            for (uint16_t block = 0; block < 2; ++block) {
                Vec sp, kp;
                Duplicate(sp, 0.f, m);
                Duplicate(kp, 0.f, m);
                for (uint16_t j = 0; j < 2; ++j) {
                    const uint32_t term = block * 2 + j;
                    RegTensor<int32_t> pk, pq;
                    Vec ak, aq, tk, tq;
                    LoadAlign(pk, y + 384 + i + 768 * term);
                    LoadAlign(pq, y + i + 768 * term);
                    Cast<float, int32_t, UNPACK_INT>(tk, pk, m);
                    Cast<float, int32_t, UNPACK_INT>(tq, pq, m);
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(ak, s->smooth + 16 * term + 8 + kh);
                    LoadAlign<float, LoadDist::DIST_BRC_B32>(aq, s->smooth + 16 * term + kh);
                    MulAddDst(kp, tk, ak, m);
                    MulAddDst(sp, tq, aq, m);
                }
                LoadAlign(scale, s->scale + block * DIM + i);
                MulAddDst(sk, kp, scale, m);
                MulAddDst(sq, sp, scale, m);
            }
            // Project raw Q/K once per shared head. Apply the original normalization
            // here. Low-rank and history always consume unquantized, normalized Q/K.
            Mul(sk, sk, ik, m);
            Mul(sq, sq, iq, m);
#pragma unroll
        for (uint16_t r = 0; r < RANK; ++r) {
            Vec a, b;
            Duplicate(a, ck[r], m);
            Duplicate(b, cq[r], m);
            MulAddDst(sk, cols[r], a, m);
            MulAddDst(sq, cols[r], b, m);
        }
        Vec v, d;
        LoadBf16(v, s->v + i, m);
        Vec &pred = i == 0 ? dk0 : dk1;
        Vec &proj = i == 0 ? dq0 : dq1;
        MulAddDst(pred, sk, suffix, m);
        MulAddDst(proj, sq, suffix, m);
        Mul(pred, pred, alpha, m);
        Mul(proj, proj, alpha, m);
        Sub(d, v, pred, m);
        Mul(d, d, beta, m);
        StoreAlign(s->update + i, d, m);
        MulAddDst(proj, d, qk, m);
        Muls(proj, proj, 0.08838834764831845f, m);
        RegTensor<bfloat16_t> out;
        Cast<bfloat16_t, float, ROUND_BF16>(out, proj, m);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(s->out + i, out, m);
    }
}
} // namespace GdnReplay
