// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace moon {
using namespace AscendC;

constexpr int dmaWords = 32 / sizeof(float);
constexpr int statusWords = dmaWords;
constexpr int scanWidth = 248320;
constexpr int stripeSize = 256;
constexpr int lanes = 32;
constexpr int stepSize = lanes * stripeSize;
constexpr int groupSize = 64;
constexpr int groupsPerStripe = stripeSize / groupSize;
constexpr int outputTiles = 16;
constexpr int span = scanWidth / outputTiles;
constexpr float maskValue = -__builtin_inff();
constexpr int groupCount = stepSize / groupSize;
constexpr int chunk = 4096;
constexpr int tiles = (scanWidth + chunk - 1) / chunk;
#ifdef VLLM_ASCEND_MOON_A5
// Empirical 950PR profile.
constexpr int prefixLimit = 5120;
constexpr int reduceStep = 31616;
#else
constexpr int prefixLimit = 4096;
constexpr int reduceStep = 24416;
#endif
constexpr int ubBytes = 196352;
constexpr float pad = -1.e30f;

static_assert(scanWidth % stripeSize == 0 && scanWidth % outputTiles == 0);

using ScanQueue = TQue<QuePosition::VECIN, 2>;

template <int len, int times> __aicore__ inline void mergeFour(LocalTensor<float> dst, LocalTensor<float> src) {
    const uint16_t lens[4] = {len, len, len, len};
    MrgSort(dst, MrgSortSrcList<float>(src, src[2 * len], src[4 * len], src[6 * len]),
            MrgSort4Info(lens, false, 15, times));
    PipeBarrier<PIPE_V>();
}

constexpr int extraStripes = scanWidth % stepSize / stripeSize;
__aicore__ inline int fullStripes(int lane) { return scanWidth / stepSize + (lane < extraStripes); }

__aicore__ inline void readStripe(GlobalTensor<float> src, int lane, ScanQueue& in) {
    // Unlike DataCopyPad, DataCopy uses 32-byte blocks for both strides and lengths.
    int full = fullStripes(lane);
    int start = lane * stripeSize;
    auto load = in.AllocTensor<float>();
    DataCopy(load, src[start], DataCopyParams(static_cast<uint16_t>(full), stripeSize / 8,
                                             (stepSize - stripeSize) / 8, 0));
    in.EnQue(load);
}

// Match the short combined path of ops-nn 57a2c53e, including explicit p=1.
template <int sumOffset>
__aicore__ inline uint32_t shortCount(LocalTensor<float> ranked, LocalTensor<float> ascendingScores,
                                      LocalTensor<float> weights, int k, float p) {
    auto sum = ascendingScores[sumOffset];
    float shift = -ranked.GetValue(0);
    for (int i = 0; i < k; ++i) ascendingScores.SetValue(i, ranked.GetValue(2 * (k - 1 - i)));
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    Adds(weights, ascendingScores, shift, k);
    PipeBarrier<PIPE_V>();
    Exp(weights, weights, k);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum, weights, sum, k);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    float total = sum.GetValue(0);
    if (!(total > 0.f)) return 0;
    float inv = 1.f / total;
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    Muls(weights, weights, inv, k);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    float prefix = 0.f;
    for (int i = 0; i < k - 1; ++i) {
        prefix += weights.GetValue(i);
        if (prefix > 1.f - p) return k - i;
    }
    return 1;
}

// A stable ascending scan removes the smallest IDs
// first. Rank only tied peers and move the raw score and ID together.
template <int pairs>
__aicore__ inline void stableSplit(LocalTensor<float> t, int count, int k) {
    float edge = t.GetValue(2 * count);
    int lo = count - 1, hi = count + 1;
    while (lo && t.GetValue(2 * lo - 2) == edge) --lo;
    while (hi < k && t.GetValue(2 * hi) == edge) ++hi;
    auto bits = t.ReinterpretCast<uint32_t>();
    static_assert(pairs % 32 == 0);
    // Small always addresses the first word. Keep the compiler from
    // emitting a variable word lookup for that specialization.
    uint32_t mask[pairs / 32] = {};
    for (int i = lo; i < hi; ++i) {
        uint32_t id = bits.GetValue(2 * i + 1);
        int larger = 0;
        for (int j = lo; j < hi; ++j) larger += bits.GetValue(2 * j + 1) > id;
        if (larger < count - lo) mask[pairs == 32 ? 0 : i / 32] |= 1u << (pairs == 32 ? i : i % 32);
    }
    int dst = lo;
    for (int i = lo; i < hi; ++i) {
        if (!(mask[pairs == 32 ? 0 : i / 32] & (1u << (pairs == 32 ? i : i % 32)))) continue;
        bits.SetValue(2 * dst, bits.GetValue(2 * i));
        bits.SetValue(2 * dst + 1, bits.GetValue(2 * i + 1));
        ++dst;
    }
}

// Equal leaves in the ascending doubling prefix, low bits first.
__aicore__ inline float uniform(int n, float w) {
    float t = 0.f;
    for (; n; n >>= 1) {
        if (n & 1) t = w + t;
        w += w;
    }
    return t;
}

// Preserve CANN padding and FP32 addition order at the probability boundary.
template <int pairs>
__aicore__ inline int survivors(LocalTensor<float> ranked, LocalTensor<float> w,
                                  LocalTensor<float> tmp, int m, int h, float p) {
    const int n = m + h;
    const float base = ranked.GetValue(2*pairs-2);
    const float shift = -ranked.GetValue(0);
    const int length = n <= prefixLimit ? n : scanWidth;
    const int first = (length - n) / reduceStep * reduceStep;
    float sum = 0.f;
    int last = 0;
    for (int off = first; off < length; off += reduceStep) {
        last = length - off < reduceStep ? length - off : reduceStep;
        Duplicate(w, base, last);
        PipeBarrier<PIPE_V>();
        if (off < length - n) Duplicate(w, pad, length - n - off);
        PipeBarrier<PIPE_ALL>();
        if (off + last == length) {
            for (int i = 0; i < h; ++i) w.SetValue(last - 1 - i, ranked.GetValue(2*i));
        }
        PipeBarrier<PIPE_ALL>();
        Adds(w, w, shift, last);
        PipeBarrier<PIPE_V>();
        Exp(w, w, last);
        PipeBarrier<PIPE_V>();
        ReduceSum(tmp, w, tmp, last);
        PipeBarrier<PIPE_ALL>();
        sum += tmp.GetValue(0);
    }
    Muls(w, w, 1.f / sum, last);
    PipeBarrier<PIPE_ALL>();
    const float t = 1.f - p;
    if (n <= prefixLimit) {
        float s = 0.f;
        for (int j = 0; j < n-1; ++j) {
            s += w.GetValue(j);
            if (s > t) return n-j;
        }
        return 1;
    }
    // The final tile has more than 128 entries. At least one is the base.
    const float equal = w.GetValue(last-h-1);
    const int flat = base == pad ? length-first-h : m;
    int lo = 0, hi = flat+1;
    while (lo+1 < hi) {
        int mid = (lo+hi)/2;
        if (uniform(mid, equal) <= t) lo = mid;
        else hi = mid;
    }
    if (lo < flat) return flat-lo > m ? n : flat-lo+h;
    auto scores = w[last-h];
    for (int step = 1; step < scanWidth; step *= 2) {
        for (int i = h-1; i >= 0; --i) {
            int prev = flat+i+1-step;
            if (prev <= 0) break;
            float left = i >= step ? scores.GetValue(i-step) : uniform(prev < step ? prev : step, equal);
            scores.SetValue(i, scores.GetValue(i) + left);
        }
    }
    for (int i = 0; i < h-1; ++i)
        if (scores.GetValue(i) > t) return h-i;
    return 1;
}

// The last packet pair holds the cutoff. Only the strict head needs IDs.
template <int pairs, int maxK>
__aicore__ inline void recover(GM_ADDR input, GM_ADDR output, GM_ADDR packet, float p) {
    static_assert(maxK < pairs);
    GlobalTensor<float> src, dst, saved;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), scanWidth);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), scanWidth);
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packet), 2*pairs);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    // Workspace for normalization doubles as GatherMask and output storage.
    constexpr int maskWords = scanWidth/32;
    constexpr int workWords = reduceStep + chunk + maskWords + 1024 + 128 + 2*pairs + 64;
    static_assert(workWords * sizeof(float) < ubBytes);
    pipe.InitBuffer(buf, workWords * sizeof(float));
    auto w = buf.Get<float>();
    auto x = w[reduceStep];
    auto mask = x[chunk].ReinterpretCast<uint8_t>();
    auto tmp = x[chunk+maskWords];
    auto extra = tmp[1024].ReinterpretCast<uint8_t>();
    auto rank = tmp[1024+128];
    auto ends = rank[2*pairs].ReinterpretCast<int32_t>();
    DataCopy(rank, saved, 2*pairs);
    PipeBarrier<PIPE_ALL>();
    const float base = rank.GetValue(2*pairs-2);
    int h = 0;
    while (h < maxK && rank.GetValue(2*h) > base) ++h;
    int m = 0;
    for (int i = 0; i < tiles; ++i) {
        int off = i*chunk;
        int len = scanWidth-off < chunk ? scanWidth-off : chunk;
        DataCopy(x, src[off], len);
        PipeBarrier<PIPE_ALL>();
        CompareScalar(mask[off/8], x, base, CMPMODE::EQ, len);
        PipeBarrier<PIPE_V>();
        uint64_t hits = 0;
        GatherMask(w.ReinterpretCast<uint32_t>(), x.ReinterpretCast<uint32_t>(),
                   mask[off/8].ReinterpretCast<uint32_t>(), true, len, {1,1,8,1}, hits);
        PipeBarrier<PIPE_ALL>();
        m += int(hits);
        ends.SetValue(i, m);
    }
    int keep = survivors<pairs>(rank, w, tmp, m, h, p);
    int drop = m+h-keep;
    if (keep <= h) {
        // All surviving IDs are in the ranked packet, including a split
        // through a higher tied level. Preserve the selected original bits.
        if (keep < h && rank.GetValue(2*keep-2) == rank.GetValue(2*keep)) stableSplit<pairs>(rank, keep, h);
    }
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < tiles; ++i) {
        int off = i*chunk;
        int len = scanWidth-off < chunk ? scanWidth-off : chunk;
        if (keep <= h) {
            Duplicate(w, maskValue, len);
            PipeBarrier<PIPE_ALL>();
            for (int j = 0; j < keep; ++j) {
                uint32_t id = rank.ReinterpretCast<uint32_t>().GetValue(2*j+1) - off;
                if (id < uint32_t(len)) w.SetValue(id, rank.GetValue(2*j));
            }
        } else {
            DataCopy(x, src[off], len);
            PipeBarrier<PIPE_ALL>();
            int prior = i ? ends.GetValue(i-1) : 0;
            if (drop <= prior || drop >= ends.GetValue(i)) {
                if (drop <= prior) CompareScalar(extra, x, base, CMPMODE::GE, len);
                else CompareScalar(extra, x, base, CMPMODE::GT, len);
            } else {
                auto bits = mask[off/8].ReinterpretCast<uint64_t>();
                int debt = drop-prior;
                for (int j = 0; j < len/64 && debt; ++j) {
                    uint64_t word = bits.GetValue(j);
                    while (word && debt) {
                        word &= word-1;
                        --debt;
                    }
                    bits.SetValue(j, word);
                }
                PipeBarrier<PIPE_ALL>();
                CompareScalar(extra, x, base, CMPMODE::GT, len);
                PipeBarrier<PIPE_V>();
                auto a = extra.ReinterpretCast<uint16_t>();
                Or(a, a, bits.ReinterpretCast<uint16_t>(), len/16);
            }
            PipeBarrier<PIPE_V>();
            Select<float, uint8_t>(w, extra, x, maskValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, len);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[off], w, len);
        PipeBarrier<PIPE_ALL>();
    }
}
} // namespace moon
