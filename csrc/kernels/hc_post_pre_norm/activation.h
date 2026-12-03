// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <pto/pto-inst.hpp>
namespace hc_activation {
using namespace pto;
constexpr int D = 5120;
// Unified buffer layout in bytes. The 4 FP32 accumulators share this allocation
// with the BF16 residuals, temporary vectors, and reduction workspace.
constexpr int kAttention = 0, kResiduals = D * sizeof(bfloat16_t), kAccumulators = 51200,
              kInputFloat = 133120, kTemporary = 153600;
constexpr int kNormWeight = 174080, kComb = 184320, kReductionLanes = 187392, kReductionSum = 187648,
              kOne = 187680;
#ifdef __CCE_AICORE__
template <class T, int N> using V = Tile<TileType::Vec, T, 1, N, BLayout::RowMajor, 1, N>;
template <class T, int N>
using G = pto::GlobalTensor<T, pto::Shape<1, 1, 1, 1, N>, pto::Stride<N, N, N, N, 1>>;
#define VB pipe_barrier(PIPE_V)
#define F(a, b)                                                                                              \
    set_flag(a, b, EVENT_ID0);                                                                               \
    wait_flag(a, b, EVENT_ID0)
__aicore__ inline float inv_norm(V<float, D> &squares, float eps) {
    __ubuf__ float *lanes = (__ubuf__ float *)kReductionLanes;
    __ubuf__ float *sum = (__ubuf__ float *)kReductionSum;
    set_mask_norm();
    set_vector_mask(0, 0xffffffffffffffffULL);
    vector_dup(lanes, 0.f, 1, 1, 1, 8, 8);
    VB;
    vadd(lanes, (__ubuf__ float *)squares.data(), lanes, 80, 1, 1, 1, 0, 8, 0);
    VB;
    vcadd(sum, lanes, 1, 0, 1, 0, false);
    VB;
    set_vector_mask(0xffffffffffffffffULL, 0xffffffffffffffffULL);
    V<float, 8> result, one;
    TASSIGN(result, kReductionSum);
    TASSIGN(one, kOne);
    vector_dup((__ubuf__ float *)kOne, 1.0f, 1, 1, 1, 8, 8);
    VB;
    TADDS(result, result, eps);
    VB;
    TSQRT(result, result);
    VB;
    TDIV(result, one, result);
    F(PIPE_V, PIPE_S);
    float inv = result.GetValue(0);
    F(PIPE_S, PIPE_V);
    return inv;
}
#endif
__aicore__ inline void activation_rows(__gm__ bfloat16_t *a, __gm__ bfloat16_t *residual, __gm__ float *post,
                                       __gm__ float *comb, __gm__ float *pre, __gm__ bfloat16_t *gamma,
                                       __gm__ bfloat16_t *h, __gm__ bfloat16_t *y, int t,
                                       int blocks, float eps) {
    V<bfloat16_t, 4 * D> residuals;
    V<bfloat16_t, D> attn, source, weight;
    V<float, D> channels, fp, tmp;
    TASSIGN(residuals, kResiduals);
    TASSIGN(attn, kAttention);
    TASSIGN(fp, kInputFloat);
    TASSIGN(tmp, kTemporary);
    TASSIGN(weight, kNormWeight);
    G<bfloat16_t, D> gw(gamma);
    TLOAD(weight, gw);
    for (int row = AscendC::GetBlockIdx(); row < t; row += blocks) {
        G<bfloat16_t, D> ga(a + row * D);
        G<bfloat16_t, 4 * D> gr(residual + row * 4 * D);
        TLOAD(attn, ga);
        TLOAD(residuals, gr);
        V<float, 16> mat;
        TASSIGN(mat, kComb);
        G<float, 16> gm(comb + row * 16);
        TLOAD(mat, gm);
        F(PIPE_MTE2, PIPE_S);
        F(PIPE_MTE2, PIPE_V);
        TCVT(fp, attn, pto::RoundMode::CAST_NONE);
        VB;
        for (int o = 0; o < 4; o++) {
            TASSIGN(channels, kAccumulators + o * 4 * D);
            TMULS(channels, fp, post[row * 4 + o]);
        }
        VB;
        // The attention and the first BF16 residual are both dead after
        // the first source conversion. Their adjacent storage holds product 2.
        V<float, D> secondProduct, secondChannel;
        TASSIGN(secondProduct, kAttention);
        for (int i = 0; i < 4; ++i) {
            TASSIGN(source, kResiduals + i * D * sizeof(bfloat16_t));
            TCVT(fp, source, pto::RoundMode::CAST_NONE);
            VB;
            for (int o = 0; o < 4; o += 2) {
                TASSIGN(channels, kAccumulators + o * D * sizeof(float));
                TASSIGN(secondChannel, kAccumulators + (o + 1) * D * sizeof(float));
                TMULS(tmp, fp, mat.GetValue(4 * i + o));
                TMULS(secondProduct, fp, mat.GetValue(4 * i + o + 1));
                VB;
                TADD(channels, channels, tmp);
                TADD(secondChannel, secondChannel, secondProduct);
                VB;
            }
        }
        for (int o = 0; o < 4; o++) {
            TASSIGN(channels, kAccumulators + o * 4 * D);
            TASSIGN(source, kResiduals + o * D * 2);
            TCVT(source, channels, pto::RoundMode::CAST_RINT);
        }
        VB;
        for (int o = 0; o < 4; o++) {
            TASSIGN(channels, kAccumulators + o * 4 * D);
            TASSIGN(source, kResiduals + o * D * 2);
            TCVT(channels, source, pto::RoundMode::CAST_NONE);
        }
        VB;
        F(PIPE_V, PIPE_MTE3);
        G<bfloat16_t, 4 * D> gh(h + row * 4 * D);
        TSTORE(gh, residuals);
        for (int o = 0; o < 4; o++) {
            TASSIGN(channels, kAccumulators + o * 4 * D);
            if (o == 0) {
                TMULS(fp, channels, pre[row * 4]);
            } else {
                TAXPY(fp, channels, pre[row * 4 + o]);
            }
            VB;
        }
        TCVT(attn, fp, pto::RoundMode::CAST_RINT);
        VB;
        TCVT(fp, attn, pto::RoundMode::CAST_NONE);
        VB;
        TMUL(tmp, fp, fp);
        VB;
        TMULS(tmp, tmp, 1.f / D);
        VB;
        float inv = inv_norm(tmp, eps);
        TMULS(fp, fp, inv);
        TCVT(tmp, weight, pto::RoundMode::CAST_NONE);
        VB;
        TMUL(fp, fp, tmp);
        VB;
        TCVT(attn, fp, pto::RoundMode::CAST_RINT);
        VB;
        F(PIPE_V, PIPE_MTE3);
        G<bfloat16_t, D> gy(y + row * D);
        TSTORE(gy, attn);
        pipe_barrier(PIPE_ALL);
    }
}

#undef F
#undef VB
} // namespace hc_activation
