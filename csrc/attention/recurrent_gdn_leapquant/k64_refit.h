// SPDX-License-Identifier: Apache-2.0
// Ascend 950 GDN checkpoint fitting.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include "project.h"

namespace GdnReplay::K64 {
// K64 needs three FP32 residuals to compute one shared column scale.
// During replay the third matrix is still free, so stage the first two
// heads there. After quantizing the first matrix, recycle it for outputs.
struct alignas(BLOCK) Encoded {
    int8_t codes[CODE_BYTES];
    float scale[DIM * 2];
};

struct alignas(BLOCK) History {
    Encoded page;
    float d[WINDOW * DIM], g[WINDOW];
};

union alignas(BLOCK) Matrix {
    float data[DIM * DIM];
    History input[2];
    Encoded output[2];
};

struct alignas(BLOCK) Fit {
    Matrix matrix[3];  // Must start at offset zero for DMA.
    History last;
    float decay[3][LANES];
    float basis[DIM * RANK];
    float k[WINDOW * DIM], smooth[DIM], sums[3 * DIM];
    float values[RANK * DIM], oldL[RANK * DIM], oldR[RANK * DIM];
    half l[3][DIM * RANK], r[3][DIM * RANK];
};

static_assert(sizeof(Matrix) == DIM * VECTOR_BYTES);
static_assert(offsetof(Fit, matrix) == 0 && offsetof(History, page) == 0 && offsetof(Encoded, codes) == 0);
static_assert(sizeof(Fit) <= 248 * 1024);

constexpr CastTrait ROUND_INT = {RegLayout::UNKNOWN, SatMode::NO_SAT, MaskMergeMode::ZEROING,
                                 AscendC::RoundMode::CAST_RINT};

__simd_callee__ inline void Fence()
{
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
}

__simd_callee__ inline void Broadcast(Vec &x, __ubuf__ float *p)
{
    LoadAlign<float, LoadDist::DIST_BRC_B32>(x, p);
}

__simd_callee__ inline void WeightHistory(__ubuf__ History *history, uint16_t count, Vec &suffix, MaskReg &m)
{
    // Fold the suffix decay into d once, never divide by exp(g).
    Duplicate(suffix, 0.f, m);
    for (uint16_t t = 0; t < count; ++t) {
        uint16_t j = count - t - 1;
        Vec g, w, d0, d1;
        Broadcast(g, history->g + j);
        Exp(w, suffix, m);
        Add(suffix, suffix, g, m);
        LoadAlign(d0, history->d + j * DIM);
        LoadAlign(d1, history->d + j * DIM + LANES);
        Mul(d0, d0, w, m);
        Mul(d1, d1, w, m);
        StoreAlign(history->d + j * DIM, d0, m);
        StoreAlign(history->d + j * DIM + LANES, d1, m);
    }
    Exp(suffix, suffix, m);
}

template<bool CUBE>
__simd_callee__ inline void Replay(__ubuf__ Fit *s, uint16_t head, uint16_t count, MaskReg &m)
{
    auto *history = head == 2 ? &s->last : &s->matrix[2].input[head];
    auto *page = &history->page;
    Vec suffix;
    if constexpr (CUBE) {
        LoadAlign(suffix, s->decay[head]);
    } else {
        WeightHistory(history, count, suffix, m);
    }
#pragma unroll
    for (uint16_t i = 0; i < DIM; i += LANES) {
        Vec l[RANK], r[RANK];
        TiledColumns(l, s->l[head] + i * RANK, m);
        TiledColumns(r, s->r[head] + i * RANK, m);
#pragma unroll
        for (uint16_t j = 0; j < RANK; ++j) {
            Mul(l[j], l[j], suffix, m);
            StoreAlign(s->oldL + j * DIM + i, l[j], m);
            StoreAlign(s->oldR + j * DIM + i, r[j], m);
        }
    }
    // Apply the checkpoint decay to a vector of row scales at a time.
#pragma unroll
    for (uint16_t i = 0; i < 2 * DIM; i += LANES) {
        Vec scale;
        LoadAlign(scale, page->scale + i);
        Mul(scale, scale, suffix, m);
        StoreAlign(page->scale + i, scale, m);
    }
    Fence();
    Vec sm0, sm1;
    LoadAlign(sm0, s->smooth);
    LoadAlign(sm1, s->smooth + LANES);
    // Four independent output rows consume the same key and expose
    // independent accumulator chains. Preserve per-row FP32 replay order.
    constexpr uint16_t tile = 4;
    for (uint16_t row = 0; row < DIM; row += tile) {
        Vec a[tile], b[tile];
#pragma unroll
        for (uint16_t r = 0; r < tile; ++r) {
            Vec scale;
            LoadRow(a[r], b[r], page->codes + (row + r) * DIM, m);
            Mul(a[r], a[r], sm0, m);
            Mul(b[r], b[r], sm1, m);
            Broadcast(scale, page->scale + 0 * DIM + row + r);
            Mul(a[r], a[r], scale, m);
            Broadcast(scale, page->scale + 1 * DIM + row + r);
            Mul(b[r], b[r], scale, m);
        }
        if constexpr (CUBE) {
            // Fixpipe wrote D^T K directly to the destination for this head.
#pragma unroll
            for (uint16_t r = 0; r < tile; ++r) {
                Vec lo, hi;
                LoadAlign(lo, s->matrix[head].data + (row + r) * DIM);
                LoadAlign(hi, s->matrix[head].data + (row + r) * DIM + LANES);
                Add(a[r], a[r], lo, m);
                Add(b[r], b[r], hi, m);
            }
        } else {
            for (uint16_t j = 0; j < count; ++j) {
                Vec lo, hi;
                LoadAlign(lo, s->k + j * DIM);
                LoadAlign(hi, s->k + j * DIM + LANES);
#pragma unroll
                for (uint16_t r = 0; r < tile; ++r) {
                    Vec x;
                    Broadcast(x, history->d + j * DIM + row + r);
                    MulAddDst(a[r], x, lo, m);
                    MulAddDst(b[r], x, hi, m);
                }
            }
        }
        // Complete the logical FP32 state once, while the replay tile is
        // still in registers. Both sketch passes and smoothing now use it.
#pragma unroll
        for (uint16_t j = 0; j < RANK; ++j) {
            Vec lo, hi;
            LoadAlign(lo, s->oldR + j * DIM);
            LoadAlign(hi, s->oldR + j * DIM + LANES);
#pragma unroll
            for (uint16_t r = 0; r < tile; ++r) {
                Vec x;
                Broadcast(x, s->oldL + j * DIM + row + r);
                MulAddDst(a[r], x, lo, m);
                MulAddDst(b[r], x, hi, m);
            }
        }
#pragma unroll
        for (uint16_t r = 0; r < tile; ++r) {
            StoreAlign(s->matrix[head].data + (row + r) * DIM, a[r], m);
            StoreAlign(s->matrix[head].data + (row + r) * DIM + LANES, b[r], m);
        }
    }
}

__simd_callee__ inline void SubProduct(Vec &x, Vec &a, Vec &b, MaskReg &m)
{
    Vec p;
    Mul(p, a, b, m);
    Sub(x, x, p, m);
}

// Compile the triangular loops with constant indices. A dynamically indexed
// RegTensor array can spill to a VF stack outside the assigned UB buffer.
template<int J>
__simd_callee__ inline void GramRow(Vec *l, Vec *a, Vec *b, MaskReg &m)
{
#pragma unroll
    for (uint16_t k = 0; k <= J; ++k) {
        Vec &g = l[J * (J + 1) / 2 + k];
        Dot(g, a[J], b[J], a[k], b[k], m);
        Duplicate(g, g, m);
    }
}

template<int J, int K>
__simd_callee__ inline void OffDiagonal(Vec *l, Vec *a, Vec *b, MaskReg &m)
{
    constexpr int base = J * (J + 1) / 2;
    constexpr int prev = K * (K + 1) / 2;
    Vec &off = l[base + K];
#pragma unroll
    for (uint16_t i = 0; i < K; ++i) SubProduct(off, l[base + i], l[prev + i], m);
    Mul(off, off, l[prev + K], m);
    SubProduct(l[base + J], off, off, m);
    SubProduct(a[J], a[K], off, m);
    SubProduct(b[J], b[K], off, m);
}

template<int J>
__simd_callee__ inline void Solve(Vec *l, Vec *a, Vec *b, MaskReg &m)
{
    Vec &diag = l[J * (J + 1) / 2 + J];
    Vec floor, one;
    Muls(floor, diag, 1.e-6f, m);
    Maxs(floor, floor, 1.e-30f, m);
    if constexpr (J > 0) OffDiagonal<J, 0>(l, a, b, m);
    if constexpr (J > 1) OffDiagonal<J, 1>(l, a, b, m);
    if constexpr (J > 2) OffDiagonal<J, 2>(l, a, b, m);
    Max(diag, diag, floor, m);
    Sqrt(diag, diag, m);
    Duplicate(one, 1.f, m);
    Div(diag, one, diag, m);
    Mul(a[J], a[J], diag, m);
    Mul(b[J], b[J], diag, m);
}

// Two FP32 Cholesky QR passes on four 128-element columns. Inverse
// pivots have a relative floor for rank-deficient heads, as in LeapQuant.
__simd_callee__ inline void CholQR2(Vec *a, Vec *b, MaskReg &m)
{
    for (uint16_t pass = 0; pass < 2; ++pass) {
        Vec l[10];
        GramRow<0>(l, a, b, m);
        GramRow<1>(l, a, b, m);
        GramRow<2>(l, a, b, m);
        GramRow<3>(l, a, b, m);
        Solve<0>(l, a, b, m);
        Solve<1>(l, a, b, m);
        Solve<2>(l, a, b, m);
        Solve<3>(l, a, b, m);
    }
}

// Y = S^T X. Reuse each of the four coefficients for both half rows.
__simd_callee__ inline void TransposeFit(__ubuf__ float *matrix, __ubuf__ float *x, Vec *a, Vec *b, MaskReg &m)
{
#pragma unroll
    for (uint16_t j = 0; j < RANK; ++j) {
        Duplicate(a[j], 0.f, m);
        Duplicate(b[j], 0.f, m);
    }
    for (uint16_t row = 0; row < DIM; ++row) {
        Vec lo, hi;
        LoadAlign(lo, matrix + row * DIM);
        LoadAlign(hi, matrix + row * DIM + LANES);
#pragma unroll
        for (uint16_t j = 0; j < RANK; ++j) {
            Vec coeff;
            Broadcast(coeff, x + j * DIM + row);
            MulAddDst(a[j], coeff, lo, m);
            MulAddDst(b[j], coeff, hi, m);
        }
    }
}

// Keep the first projection and its orthogonal basis in registers. Reuse
// the same matrix row for all four independent reductions in S @ Q.
template<class Workspace>
__simd_callee__ inline void ForwardFit(__ubuf__ Workspace *s, uint16_t head, MaskReg &m)
{
    Vec x0[RANK], x1[RANK];
    TransposeFit(s->matrix[head].data, s->basis, x0, x1, m);
    CholQR2(x0, x1, m);
    auto *y = s->values;
    auto *matrix = s->matrix[head].data;
    UnalignRegForStore w0; __ubuf__ float *p0 = y + 0 * DIM;
    UnalignRegForStore w1; __ubuf__ float *p1 = y + 1 * DIM;
    UnalignRegForStore w2; __ubuf__ float *p2 = y + 2 * DIM;
    UnalignRegForStore w3; __ubuf__ float *p3 = y + 3 * DIM;
    for (uint16_t row = 0; row < DIM; ++row) {
        Vec lo, hi, result[RANK];
        LoadAlign(lo, matrix + row * DIM);
        LoadAlign(hi, matrix + row * DIM + LANES);
#pragma unroll
        for (uint16_t j = 0; j < RANK; ++j) {
            Dot(result[j], lo, hi, x0[j], x1[j], m);
        }
        StoreUnAlign(p0, result[0], w0, 1);
        StoreUnAlign(p1, result[1], w1, 1);
        StoreUnAlign(p2, result[2], w2, 1);
        StoreUnAlign(p3, result[3], w3, 1);
    }
    StoreUnAlignPost(p0, w0, 0);
    StoreUnAlignPost(p1, w1, 0);
    StoreUnAlignPost(p2, w2, 0);
    StoreUnAlignPost(p3, w3, 0);
}

// Pack the four columns in the exact page layout consumed by TiledColumns().
__simd_callee__ inline void PackHalf(Vec *v, __ubuf__ half *dst, MaskReg &m)
{
#pragma unroll
    for (uint16_t j = 0; j < RANK; ++j) {
        RegTensor<half> h;
        Cast<half, float, ROUND_BF16>(h, v[j], m);
        StoreAlign<half, StoreDist::DIST_PACK_B32>(dst + j * LANES, h, m);
    }
}

template<class Workspace>
__simd_callee__ inline void FitFactors(__ubuf__ Workspace *s, uint16_t head, MaskReg &m)
{
    auto *p = s->values;
    Vec a[RANK], b[RANK];
#pragma unroll
    for (uint16_t j = 0; j < RANK; ++j) {
        LoadAlign(a[j], p + j * DIM);
        LoadAlign(b[j], p + j * DIM + LANES);
    }
    CholQR2(a, b, m);
#pragma unroll
    for (uint16_t j = 0; j < RANK; ++j) {
        StoreAlign(p + j * DIM, a[j], m);
        StoreAlign(p + j * DIM + LANES, b[j], m);
    }
    PackHalf(a, s->l[head], m);
    PackHalf(b, s->l[head] + LANES * RANK, m);
    // Compute the right factor from the unrounded left factor.
    Fence();
    TransposeFit(s->matrix[head].data, p, a, b, m);
    PackHalf(a, s->r[head], m);
    PackHalf(b, s->r[head] + LANES * RANK, m);
}

template<class Workspace>
__simd_callee__ inline void Smooth(__ubuf__ Workspace *s, uint16_t head, MaskReg &m)
{
    auto *res = s->matrix[head].data;
    auto *sums = s->sums + head * DIM;
    // Read back rounded factors so the residual absorbs FP16 roundoff.
    for (uint16_t i = 0; i < DIM; i += LANES) {
        Vec l[RANK];
        TiledColumns(l, s->l[head] + i * RANK, m);
#pragma unroll
        for (uint16_t j = 0; j < RANK; ++j) StoreAlign(s->values + j * DIM + i, l[j], m);
    }
    Fence();
    // A row has two register-width halves. Reuse each broadcast
    // coefficient across both, keeping the FP32 order within each lane.
    Vec r0[RANK], r1[RANK], sum0, sum1;
    TiledColumns(r0, s->r[head], m);
    TiledColumns(r1, s->r[head] + LANES * RANK, m);
    // Each factor came from FP16. Its product has at most 22 bits of
    // precision and fits exactly in FP32, including subnormal FP16 inputs.
    // Negate the right factor once and fuse the per-row multiply/subtract.
#pragma unroll
    for (uint16_t j = 0; j < RANK; ++j) {
        Muls(r0[j], r0[j], -1.f, m);
        Muls(r1[j], r1[j], -1.f, m);
    }
    Duplicate(sum0, 0.f, m);
    Duplicate(sum1, 0.f, m);
    for (uint16_t row = 0; row < DIM; ++row) {
        Vec a, b;
        LoadAlign(a, res + row * DIM);
        LoadAlign(b, res + row * DIM + LANES);
#pragma unroll
        for (uint16_t j = 0; j < RANK; ++j) {
            Vec x;
            Broadcast(x, s->values + j * DIM + row);
            MulAddDst(a, x, r0[j], m);
            MulAddDst(b, x, r1[j], m);
        }
        StoreAlign(res + row * DIM, a, m);
        StoreAlign(res + row * DIM + LANES, b, m);
        Abs(a, a, m);
        Abs(b, b, m);
        Add(sum0, sum0, a, m);
        Add(sum1, sum1, b, m);
    }
    StoreAlign(sums, sum0, m);
    StoreAlign(sums + LANES, sum1, m);
}

__simd_callee__ inline void Codes(__ubuf__ int8_t *dst, Vec &x, Vec &scale, MaskReg &m)
{
    Vec normal;
    RegTensor<int32_t> rounded;
    Div(normal, x, scale, m);
    Cast<int32_t, float, ROUND_INT>(rounded, normal, m);
    // Row max / 127 bounds nearest-even rounded values to [-127,127].
    StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(dst, (RegTensor<int8_t> &)rounded, m);
}

template<class Workspace>
__simd_callee__ inline void Quantize(__ubuf__ Workspace *s, __ubuf__ Encoded *page, __ubuf__ float *res, MaskReg &m)
{
    Vec sm0, sm1;
    LoadAlign(sm0, s->smooth);
    LoadAlign(sm1, s->smooth + LANES);
    UnalignRegForStore w0; auto sc0 = page->scale + 0 * DIM;
    UnalignRegForStore w1; auto sc1 = page->scale + 1 * DIM;
    for (uint16_t row = 0; row < DIM; ++row) {
        Vec a, b, lo, hi;
        LoadAlign(a, res + row * DIM);
        LoadAlign(b, res + row * DIM + LANES);
        Div(a, a, sm0, m);
        Div(b, b, sm1, m);
        Abs(lo, a, m);
        Abs(hi, b, m);
        Vec p0;
        ReduceMax(p0, lo, m);
        Maxs(p0, p0, 1.e-12f, m);
        Muls(p0, p0, 1.f / 127.f, m);
        StoreUnAlign(sc0, p0, w0, 1);
        Duplicate(p0, p0, m);
        Vec p1;
        ReduceMax(p1, hi, m);
        Maxs(p1, p1, 1.e-12f, m);
        Muls(p1, p1, 1.f / 127.f, m);
        StoreUnAlign(sc1, p1, w1, 1);
        Duplicate(p1, p1, m);
        Codes(page->codes + row * DIM, a, p0, m);
        Codes(page->codes + row * DIM + 64, b, p1, m);
    }
    StoreUnAlignPost(sc0, w0, 0);
    StoreUnAlignPost(sc1, w1, 0);
}

template<bool PREFILL, class Workspace>
__simd_vf__ inline void RefitHead(__ubuf__ Workspace *s, uint16_t head, uint16_t count)
{
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    if constexpr (!PREFILL) Replay<false>(s, head, count, m);
    Fence();
    ForwardFit(s, head, m);
    Fence();
    FitFactors(s, head, m);
    Fence();
    Smooth(s, head, m);
}

template<class Workspace>
__simd_vf__ inline void SharedSmooth(__ubuf__ Workspace *s)
{
    auto *sums = s->sums;
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    Fence();
    for (uint16_t j = 0; j < DIM; j += LANES) {
        Vec a, b, c;
        LoadAlign(a, sums + j);
        LoadAlign(b, sums + DIM + j);
        LoadAlign(c, sums + 2 * DIM + j);
        Add(a, a, b, m);
        Add(a, a, c, m);
        Muls(a, a, 1.f / (3 * DIM), m);
        Sqrt(a, a, m);
        Maxs(a, a, 1.e-7f, m);
        StoreAlign(s->smooth + j, a, m);
    }
    Fence();
}

__simd_vf__ inline void FinishInt(__ubuf__ Fit *s, uint16_t head)
{
    MaskReg m = CreateMask<float, MaskPattern::ALL>();
    // The first quantized head frees matrix 0 for the next two outputs.
    auto *page = head == 0 ? &s->last.page : &s->matrix[0].output[head - 1];
    Quantize(s, page, s->matrix[head].data, m);
}
} // namespace GdnReplay::K64
