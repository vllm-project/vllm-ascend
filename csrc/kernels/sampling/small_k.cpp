// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int statusWords = 8; // One 32-byte DMA block per row.
constexpr int scanWidth = 248320;
constexpr int pairs = 32; // score/ID pairs per lane
constexpr int stripeSize = 256;
constexpr int stepSize = 32 * stripeSize;
constexpr int groupsPerStripe = stripeSize / 64;
constexpr int pairWords = 32 * pairs * 2;
constexpr int scratchWords = pairWords + 256;
constexpr uint32_t scratchBytes = scratchWords * sizeof(float);
constexpr int span = scanWidth / 16;
static_assert(scanWidth == 248320 && scanWidth % stripeSize == 0);
static_assert(scratchBytes == 9216 && span <= 16384);
using ScanQueue = TQue<QuePosition::VECIN, 2>;

template <int len, int times> __aicore__ inline void mergeFour(LocalTensor<float> dst, LocalTensor<float> src) {
    const uint16_t lens[4] = {len, len, len, len};
    MrgSort(dst, MrgSortSrcList<float>(src, src[2 * len], src[4 * len], src[6 * len]),
            MrgSort4Info(lens, false, 15, times));
    PipeBarrier<PIPE_V>();
}

// 970 stripes per row. The first ten lanes read 31 stripes, the rest 30.
constexpr int extraStripes = scanWidth % stepSize / stripeSize;
__aicore__ inline int fullStripes(int lane) { return scanWidth / stepSize + (lane < extraStripes); }

__aicore__ inline void readStripe(GlobalTensor<float> src, int lane, ScanQueue& in) {
    // Every fragment is a multiple of 64 scores.
    // Unlike DataCopyPad, DataCopy uses 32-byte blocks for both strides and lengths.
    int full = fullStripes(lane);
    int start = lane * stripeSize;
    auto load = in.AllocTensor<float>();
    DataCopy(load, src[start], DataCopyParams(static_cast<uint16_t>(full), stripeSize / 8,
                                             (stepSize - stripeSize) / 8, 0));
    in.EnQue(load);
}

// Keep the best 32 pairs from the eight strongest groups of 64.
// The ninth maximum bounds every discarded group, including ties.
__aicore__ inline float rankLane(int lane, ScanQueue& in, LocalTensor<float> mergeInput) {
    // Word offsets: two merge buffers, selected scores, IDs, maxima, indices, ranked maxima.
    auto mergedGroups = mergeInput[1024];
    auto selectedScores = mergeInput[2048];
    auto ids = mergeInput[2560].ReinterpretCast<int32_t>();
    auto peaks = mergeInput[3072];
    auto groupIndices = mergeInput[3200].ReinterpretCast<int32_t>();
    auto rankedPeaks = mergeInput[3328];
    CreateVecIndex(groupIndices, int32_t(0), 128);
    PipeBarrier<PIPE_V>();
    auto scores = in.DeQue<float>();
    int padded = fullStripes(lane) * stripeSize;
    if (padded < 8192) Duplicate(scores[padded], -__builtin_inff(), 8192 - padded);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peaks, scores, 64, 128, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Sort32(mergeInput, peaks, groupIndices.ReinterpretCast<uint32_t>(), 4);
    PipeBarrier<PIPE_V>();
    mergeFour<32, 1>(rankedPeaks, mergeInput);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    for (int j = 0; j < 8; j++) {
        int g = rankedPeaks.ReinterpretCast<uint32_t>().GetValue(2 * j + 1);
        DataCopy(selectedScores[j * 64], scores[g * 64], 64);
        int group = (g / groupsPerStripe * 32 + lane) * groupsPerStripe + g % groupsPerStripe;
        Adds(ids[j * 64], groupIndices, int32_t(group * 64), 64);
    }
    PipeBarrier<PIPE_V>();
    Sort32(mergeInput, selectedScores, ids.ReinterpretCast<uint32_t>(), 16);
    PipeBarrier<PIPE_V>();
    mergeFour<32, 4>(mergedGroups, mergeInput);
    const uint16_t lens[4] = {32, 32, 32, 32};
    MrgSort(mergeInput, MrgSortSrcList<float>(mergedGroups, mergedGroups[256], mergedGroups[512], mergedGroups[768]),
            MrgSort4Info(lens, false, 15, 1));
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    in.FreeTensor(scores);
    return rankedPeaks.GetValue(16);
}

__aicore__ inline void scanStream(GM_ADDR input, GM_ADDR scratch, uint32_t rows) {
    GlobalTensor<float> src, ws;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), rows * scanWidth);
    ws.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch), rows * scratchWords);
    TPipe pipe;
    ScanQueue in;
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(in, 2, 8192 * 4);
    pipe.InitBuffer(tmp, 4096 * 4);
    auto a = tmp.Get<float>();
    auto bound = a[3584];
    uint32_t first = GetBlockIdx(), step = GetBlockNum(), jobs = rows * 32;
    if (first >= jobs) return;
    readStripe(src[(first / 32) * scanWidth], first % 32, in);
    for (uint32_t j = first; j < jobs; j += step) {
        uint32_t next = j + step;
        if (next < jobs) readStripe(src[(next / 32) * scanWidth], next % 32, in);
        // The next load can run while we wait to reuse the current output UB.
        if (j != first) {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        float ninth = rankLane(j % 32, in, a);
        Duplicate(bound, ninth, 8);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        uint32_t row = (j / 32) * scratchWords;
        DataCopy(ws[row + (j % 32) * 2 * pairs], a, 2 * pairs);
        DataCopy(ws[row + pairWords + (j % 32) * 8], bound, 8);
    }
}

// A stable ascending scan removes the smallest IDs
// first. Rank only tied peers and move the raw score and ID together.
__aicore__ inline void stableSplit(LocalTensor<float> t, int count, int k) {
    float edge = t.GetValue(2 * count);
    int lo = count - 1, hi = count + 1;
    while (lo && t.GetValue(2 * lo - 2) == edge) --lo;
    while (hi < k && t.GetValue(2 * hi) == edge) ++hi;
    auto bits = t.ReinterpretCast<uint32_t>();
    uint32_t mask = 0;
    for (int i = lo; i < hi; ++i) {
        uint32_t id = bits.GetValue(2 * i + 1);
        int larger = 0;
        for (int j = lo; j < hi; ++j) larger += bits.GetValue(2 * j + 1) > id;
        if (larger < count - lo) mask |= 1u << i;
    }
    int dst = lo;
    for (int i = lo; i < hi; ++i) {
        if (!(mask & (1u << i))) continue;
        bits.SetValue(2 * dst, bits.GetValue(2 * i));
        bits.SetValue(2 * dst + 1, bits.GetValue(2 * i + 1));
        ++dst;
    }
}

// Match the short combined path of ops-nn 57a2c53e, including explicit p=1.
__aicore__ inline uint32_t shortCount(LocalTensor<float> ranked, LocalTensor<float> x,
                                      LocalTensor<float> w, int k, float p) {
    auto sum = x[128];
    float shift = -ranked.GetValue(0);
    for (int i = 0; i < k; ++i) x.SetValue(i, ranked.GetValue(2 * (k - 1 - i)));
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    Adds(w, x, shift, k);
    PipeBarrier<PIPE_V>();
    Exp(w, w, k);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum, w, sum, k);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    float total = sum.GetValue(0);
    if (!(total > 0.f)) return 0;
    float inv = 1.f / total;
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    Muls(w, w, inv, k);
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    float prefix = 0.f;
    for (int i = 0; i < k - 1; ++i) {
        prefix += w.GetValue(i);
        if (prefix > 1.f - p) return k - i;
    }
    return 1;
}

// Only a strict cutoff above all omitted maxima certifies a complete prefix.
// Rank 32 must exist as a witness outside the inclusive Top-K set.
__aicore__ inline uint32_t selectCount(LocalTensor<float> t, LocalTensor<float> limits,
                                      LocalTensor<float> a, LocalTensor<float> b, int k, float p, bool hasP) {
    if (k < 1 || k >= pairs || (hasP && !(p > 0.f && p <= 1.f))) return 0;
    float cutoff = t.GetValue(2 * (k - 1));
    for (int i = 0; i < 4; ++i)
        if (!(cutoff > limits.GetValue(i))) return 0;
    while (k < pairs && t.GetValue(2 * k) == cutoff) ++k;
    if (k == pairs) return 0;
    // An explicit P=1 still takes the FP32 prefix path.
    if (!hasP) return k;
    uint32_t count = shortCount(t, a, b, k, p);
    if (count && count < k && t.GetValue(2 * count - 2) == t.GetValue(2 * count))
        stableSplit(t, count, k);
    return count;
}

__aicore__ inline void finishLane(GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
                                  int lane, int writers, int k, float p, bool hasP, float maskValue) {
    GlobalTensor<float> ws, dst;
    ws.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch), scratchWords);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), scanWidth);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(in, 1, scratchWords * 4);
    pipe.InitBuffer(tmp, 20000 * 4);
    auto mergeInput = tmp.Get<float>();
    auto mergedGroups = mergeInput[pairWords];
    auto ranked = mergeInput[pairWords + 512];
    auto limits = mergeInput[pairWords + 768];
    auto flag = mergeInput[pairWords + 832];
    auto outputTile = mergeInput[pairWords + 896];
    auto load = in.AllocTensor<float>();
    DataCopy(load, ws, scratchWords);
    in.EnQue(load);
    Duplicate(outputTile, maskValue, span);
    auto data = in.DeQue<float>();
    WholeReduceMax(limits, data[pairWords], 64, 4, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    mergeFour<pairs, 8>(mergeInput, data);
    constexpr int run = pairs * 8;
    const uint16_t full[4] = {32, 32, 32, 32};
    MrgSort(mergedGroups, MrgSortSrcList<float>(mergeInput, mergeInput[run], mergeInput[2 * run], mergeInput[3 * run]),
            MrgSort4Info(full, false, 15, 1));
    MrgSort(mergedGroups[256], MrgSortSrcList<float>(mergeInput[4 * run], mergeInput[5 * run], mergeInput[6 * run], mergeInput[7 * run]),
            MrgSort4Info(full, false, 15, 1));
    PipeBarrier<PIPE_V>();
    const uint16_t lens[4] = {32, 32, 0, 0};
    MrgSort(ranked, MrgSortSrcList<float>(mergedGroups, mergedGroups[256], mergeInput, mergeInput),
            MrgSort4Info(lens, false, 3, 1));
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    uint32_t count = selectCount(ranked, limits, mergeInput, mergedGroups, k, p, hasP);
    if (!lane) {
        GlobalTensor<uint32_t> code;
        code.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(status), statusWords);
        Duplicate(flag.ReinterpretCast<uint32_t>(), count, statusWords);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(code, flag.ReinterpretCast<uint32_t>(), statusWords);
    }
    // Writers own disjoint tiles. A decline leaves the entire output row untouched.
    for (int tile = lane; count && tile < 16; tile += writers) {
        int start = tile * span;
        if (tile != lane) {
            // Finish reading the previous DMA source before reusing it.
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            Duplicate(outputTile, maskValue, span);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }
        for (int i = 0; i < count; i++) {
            uint32_t off = ranked.ReinterpretCast<uint32_t>().GetValue(2 * i + 1) - start;
            if (off < span)
                outputTile.SetValue(off, ranked.GetValue(i * 2));
        }
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        DataCopyPad(dst[start], outputTile, DataCopyExtParams(1, span * 4, 0, 0, 0));
    }
    in.FreeTensor(data);
}
} // namespace

extern "C" __global__ __aicore__ void moon_scan(GM_ADDR input, GM_ADDR scratch, uint32_t rows) {
    scanStream(input, scratch, rows);
}

extern "C" __global__ __aicore__ void moon_finish(GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
                                                  GM_ADDR ks, GM_ADDR ps, uint32_t rows, uint32_t writers,
                                                  uint32_t hasP, float maskValue) {
    constexpr uint64_t rowBytes = scanWidth * sizeof(float);
    GlobalTensor<int32_t> k;
    GlobalTensor<float> p;
    k.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ks), rows);
    if (hasP) p.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ps), rows);
    for (uint32_t j = GetBlockIdx(); j < writers * rows; j += GetBlockNum()) {
        uint32_t r = j / writers;
        int limit = k.GetValue(r);
        float prob = hasP ? p.GetValue(r) : 0.f;
        finishLane(scratch + uint64_t(r) * scratchBytes, output + r * rowBytes,
                   status + r * statusWords * sizeof(uint32_t), j % writers, writers, limit, prob, hasP != 0, maskValue);
    }
}

// Return -1 before enqueue on invalid metadata. Callers must also check each row's status.
extern "C" int launch_moon_filter(uint8_t *input, uint8_t *output, uint8_t *status, uint8_t *ks,
                             uint8_t *ps, uint32_t rows, uint32_t blocks, void *stream, uint32_t width,
                             float maskValue) {
    // Scan addresses are in 32-bit words. Finish uses 64-bit byte offsets.
    if (!input || !output || !status || !ks || !rows || !blocks ||
        width != scanWidth || rows > UINT32_MAX / scanWidth || blocks > UINT32_MAX - rows * 32)
        return -1;
    auto scratch = status + statusWords * sizeof(uint32_t) * rows;
    // One writer per row beyond one wave.
    uint32_t capacity = blocks < rows ? 1 : blocks / rows;
    if (capacity > 16) capacity = 16;
    uint32_t tiles = (16 + capacity - 1) / capacity;
    uint32_t writers = (16 + tiles - 1) / tiles;
    uint32_t finishBlocks = blocks < writers * rows ? blocks : writers * rows;
    moon_scan<<<blocks, nullptr, stream>>>(input, scratch, rows);
    moon_finish<<<finishBlocks, nullptr, stream>>>(scratch, output, status, ks, ps ? ps : ks,
                                                   rows, writers, ps != nullptr, maskValue);
    return 0;
}
