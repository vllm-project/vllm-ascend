// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;
namespace {
constexpr int dmaWords = 32 / sizeof(float);
constexpr int statusWords = dmaWords;
constexpr int scanWidth = 248320;
constexpr int pairs = 32;
constexpr int stripeSize = 256;
constexpr int lanes = 32;
constexpr int stepSize = lanes * stripeSize;
constexpr int groupSize = 64;
constexpr int groupsPerStripe = stripeSize / groupSize;
constexpr int pairWords = lanes * pairs * 2;
constexpr int scratchWords = pairWords;
constexpr uint32_t scratchBytes = scratchWords * sizeof(float);
constexpr int outputTiles = 16;
constexpr int span = scanWidth / outputTiles;
constexpr float maskValue = -__builtin_inff();
// Unified buffer offsets in 32-bit words. Sort records contain a score and an ID.
constexpr int groupCount = stepSize / groupSize;
constexpr int selectedGroups = 8;
constexpr int selectedCount = selectedGroups * groupSize;
constexpr int scanMergeOffset = 2 * selectedCount;
constexpr int scoresOffset = scanMergeOffset + 2 * selectedCount;
constexpr int idsOffset = scoresOffset + selectedCount;
constexpr int peaksOffset = idsOffset + selectedCount;
constexpr int indicesOffset = peaksOffset + groupCount;
constexpr int rankedPeaksOffset = indicesOffset + groupCount;
constexpr int boundOffset = rankedPeaksOffset + 2 * groupCount;
constexpr int scanBufferWords = boundOffset + dmaWords;
constexpr int rankedOffset = pairWords + 8 * pairs * 2;
constexpr int limitsOffset = rankedOffset + 4 * pairs * 2;
constexpr int vectorWords = 256 / sizeof(float);
constexpr int flagOffset = limitsOffset + vectorWords;
constexpr int tileOffset = flagOffset + vectorWords;
constexpr int finishBufferWords = tileOffset + span;
static_assert(scanWidth % stripeSize == 0 && scanWidth % outputTiles == 0);
static_assert(scratchBytes <= 9216 && span <= 16384);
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
__aicore__ inline float rankLane(int lane, ScanQueue& in, LocalTensor<float> rankedPairs) {
    auto mergedGroups = rankedPairs[scanMergeOffset];
    auto selectedScores = rankedPairs[scoresOffset];
    auto ids = rankedPairs[idsOffset].ReinterpretCast<int32_t>();
    auto peaks = rankedPairs[peaksOffset];
    auto groupIndices = rankedPairs[indicesOffset].ReinterpretCast<int32_t>();
    auto rankedPeaks = rankedPairs[rankedPeaksOffset];
    // CreateVecIndex may seed through scalar stores. Do not overwrite
    // indices still consumed by the previous job's vector Sort32.
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    CreateVecIndex(groupIndices, int32_t(lane * groupCount), groupCount);
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    PipeBarrier<PIPE_V>();
    auto scores = in.DeQue<float>();
    int padded = fullStripes(lane) * stripeSize;
    if (padded < stepSize) Duplicate(scores[padded], maskValue, stepSize - padded);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peaks, scores, groupSize, groupCount, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    Sort32(rankedPairs, peaks, groupIndices.ReinterpretCast<uint32_t>(), 4);
    PipeBarrier<PIPE_V>();
    mergeFour<32, 1>(rankedPeaks, rankedPairs);
    in.FreeTensor(scores);
    return 0.f;
}
__aicore__ inline void scanStream(GM_ADDR input, GM_ADDR scratch, uint32_t rows) {
    GlobalTensor<float> src, ws;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), rows * scanWidth);
    ws.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch), rows * scratchWords);
    TPipe pipe;
    ScanQueue in;
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(in, 2, stepSize * sizeof(float));
    pipe.InitBuffer(tmp, scanBufferWords * sizeof(float));
    auto rankedPairs = tmp.Get<float>();
    auto bound = rankedPairs[boundOffset];
    uint32_t first = GetBlockIdx(), step = GetBlockNum(), jobs = rows * lanes;
    if (first >= jobs) return;
    readStripe(src[(first / lanes) * scanWidth], first % lanes, in);
    for (uint32_t j = first; j < jobs; j += step) {
        uint32_t next = j + step;
        if (next < jobs) readStripe(src[(next / lanes) * scanWidth], next % lanes, in);
        if (j != first) {
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        float omittedGroupMax = rankLane(j % lanes, in, rankedPairs);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        uint32_t row = (j / lanes) * scratchWords;
        DataCopy(ws[row + (j % lanes) * 2 * pairs], rankedPairs[rankedPeaksOffset], 2 * pairs);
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
__aicore__ inline uint32_t shortCount(LocalTensor<float> ranked, LocalTensor<float> ascendingScores,
                                      LocalTensor<float> weights, int k, float p) {
    auto sum = ascendingScores[2 * vectorWords];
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
__aicore__ inline uint32_t selectCount(LocalTensor<float> t, LocalTensor<float> limits,
                                      LocalTensor<float> ascendingScores, LocalTensor<float> weights,
                                      int k, float p, bool hasP) {
    if (k < 1 || k >= pairs || (hasP && !(p > 0.f && p <= 1.f))) return 0;
    float cutoff = t.GetValue(2 * (k - 1));
    for (int i = 0; i < 4; ++i)
        if (!(cutoff > limits.GetValue(i))) return 0;
    while (k < pairs && t.GetValue(2 * k) == cutoff) ++k;
    const bool hasLowerWitness = k < pairs;
    if (!hasLowerWitness) return 0;
    if (!hasP) return k;
    uint32_t count = shortCount(t, ascendingScores, weights, k, p);
    if (count && count < k && t.GetValue(2 * count - 2) == t.GetValue(2 * count))
        stableSplit(t, count, k);
    return count;
}
constexpr int gatherSize = pairs * groupSize;
__aicore__ inline void gatherRank(GM_ADDR input, int k, LocalTensor<float> ranked,
                                  TQue<QuePosition::VECIN, 1>& gather, LocalTensor<float> work) {
    GlobalTensor<float> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), scanWidth);
    auto scores = gather.AllocTensor<float>();
    auto ids = work.ReinterpretCast<uint32_t>();
    auto sorted = work[gatherSize];
    auto merged = sorted[2 * gatherSize];
    float floor = ranked.GetValue(2 * (k - 1));
    int n = 0;
    for (int j = 0; j < pairs; ++j) {
        float score = ranked.GetValue(2 * j);
        if (score == maskValue || score < floor) break;
        uint32_t code = ranked.ReinterpretCast<uint32_t>().GetValue(2 * j + 1);
        uint32_t g = code % groupCount;
        uint32_t group = (g / groupsPerStripe * lanes + code / groupCount) * groupsPerStripe + g % groupsPerStripe;
        DataCopy(scores[n], src[group * groupSize], groupSize);
        CreateVecIndex(ids[n].ReinterpretCast<int32_t>(), int32_t(group * groupSize), groupSize);
        n += groupSize;
    }
    gather.EnQue(scores);
    auto live = gather.DeQue<float>();
    if (n < gatherSize) {
        Duplicate(live[n], maskValue, gatherSize - n);
        Duplicate(ids[n], uint32_t(0), gatherSize - n);
    }
    PipeBarrier<PIPE_V>();
    Sort32(sorted, live, ids, 64);
    PipeBarrier<PIPE_V>();
    mergeFour<32, 16>(merged, sorted);
    mergeFour<128, 4>(sorted, merged);
    const uint16_t lens[4] = {32, 32, 32, 32};
    MrgSort(ranked, MrgSortSrcList<float>(sorted, sorted[1024], sorted[2048], sorted[3072]),
            MrgSort4Info(lens, false, 15, 1));
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    gather.FreeTensor(live);
}
__aicore__ inline void finishLane(GM_ADDR input, GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
                                  GM_ADDR declined,
                                  int lane, int writers, int k, float p, bool hasP) {
    GlobalTensor<float> ws, dst;
    ws.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch), scratchWords);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), scanWidth);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(in, 1, scratchBytes);
    pipe.InitBuffer(tmp, finishBufferWords * sizeof(float));
    TQue<QuePosition::VECIN, 1> gather;
    TBuf<QuePosition::VECCALC> work;
    pipe.InitBuffer(gather, 1, gatherSize * sizeof(float));
    pipe.InitBuffer(work, 5 * gatherSize * sizeof(float));
    auto mergeInput = tmp.Get<float>();
    auto mergedGroups = mergeInput[pairWords];
    auto ranked = mergeInput[rankedOffset];
    auto limits = mergeInput[limitsOffset];
    auto flag = mergeInput[flagOffset];
    auto outputTile = mergeInput[tileOffset];
    auto load = in.AllocTensor<float>();
    DataCopy(load, ws, scratchWords);
    in.EnQue(load);
    Duplicate(outputTile, maskValue, span);
    auto data = in.DeQue<float>();
    Duplicate(limits, maskValue, vectorWords);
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
    if (k > 0 && k < pairs) gatherRank(input, k, ranked, gather, work.Get<float>());
    uint32_t count = selectCount(ranked, limits, mergeInput, mergedGroups, k, p, hasP);
    if (!lane) {
        GlobalTensor<uint32_t> code;
        code.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(status), statusWords);
        Duplicate(flag.ReinterpretCast<uint32_t>(), count, statusWords);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(code, flag.ReinterpretCast<uint32_t>(), statusWords);
        if (!count && k > 0 && k < pairs) {
            GlobalTensor<float> packet;
            packet.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(declined), 2 * pairs);
            DataCopy(packet, ranked, 2 * pairs);
        }
    }
    for (int tile = lane; count && tile < outputTiles; tile += writers) {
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
}
extern "C" __global__ __aicore__ void moon_device_scan(GM_ADDR input, GM_ADDR scratch, uint32_t rows) {
    scanStream(input, scratch, rows);
}
extern "C" __global__ __aicore__ void moon_device_finish(GM_ADDR input, GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
                                                  GM_ADDR ks, GM_ADDR ps, uint32_t rows, uint32_t writers,
                                                  uint32_t hasP) {
    constexpr uint64_t rowBytes = scanWidth * sizeof(float);
    GlobalTensor<int32_t> k;
    GlobalTensor<float> p;
    k.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(ks), rows);
    if (hasP) p.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(ps), rows);
    for (uint32_t j = GetBlockIdx(); j < writers * rows; j += GetBlockNum()) {
        uint32_t r = j / writers;
        int limit = k.GetValue(r);
        float prob = hasP ? p.GetValue(r) : 0.f;
        finishLane(input + r * rowBytes, scratch + uint64_t(r) * scratchBytes, output + r * rowBytes,
                   status + r * statusWords * sizeof(uint32_t),
                   scratch + rows * scratchBytes + r * 2 * pairs * sizeof(float),
                   j % writers, writers, limit, prob, hasP != 0);
    }
}
// Return -1 before enqueue on invalid metadata. Callers must also check each row's status.
extern "C" int launch_moon_scan(uint8_t *input, uint8_t *output, uint8_t *status, uint8_t *ks,
                             uint8_t *ps, uint32_t rows, uint32_t blocks, void *stream, uint32_t width) {
    if (!input || !output || !status || !ks || !rows || !blocks ||
        width != scanWidth || rows > UINT32_MAX / scanWidth || blocks > UINT32_MAX - rows * lanes)
        return -1;
    auto scratch = status + statusWords * sizeof(uint32_t) * rows;
    uint32_t capacity = blocks < rows ? 1 : blocks / rows;
    if (capacity > outputTiles) capacity = outputTiles;
    uint32_t tiles = (outputTiles + capacity - 1) / capacity;
    uint32_t writers = (outputTiles + tiles - 1) / tiles;
    uint32_t finishBlocks = blocks < writers * rows ? blocks : writers * rows;
    moon_device_scan<<<blocks, nullptr, stream>>>(input, scratch, rows);
    moon_device_finish<<<finishBlocks, nullptr, stream>>>(input, scratch, output, status, ks, ps ? ps : ks,
                                                   rows, writers, ps != nullptr);
    return 0;
}
namespace {
constexpr int chunk = 4096;
constexpr int tiles = (scanWidth + chunk - 1) / chunk;
constexpr int reduceStep = 24416;
constexpr float pad = -1.e30f;
constexpr int packetBytes = pairs * 2 * sizeof(float);
static_assert(scratchBytes + 32 + packetBytes <= 9216);
// Equal leaves in the ascending doubling prefix, low bits first.
__aicore__ inline float uniform(int n, float w) {
    float t = 0.f;
    for (; n; n >>= 1) {
        if (n & 1) t = w + t;
        w += w;
    }
    return t;
}
__aicore__ inline int survivors(LocalTensor<float> ranked, LocalTensor<float> w,
                                  LocalTensor<float> tmp, int m, int h, float p) {
    const int n = m + h;
    const float base = ranked.GetValue(62);
    const float shift = -ranked.GetValue(0);
    const int length = n <= 4096 ? n : scanWidth;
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
    if (n <= 4096) {
        float s = 0.f;
        for (int j = 0; j < n-1; ++j) {
            s += w.GetValue(j);
            if (s > t) return n-j;
        }
        return 1;
    }
    // The final tile has more than 32 entries. At least one is the base.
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
__aicore__ inline void recover(GM_ADDR input, GM_ADDR output, GM_ADDR packet, float p) {
    GlobalTensor<float> src, dst, saved;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), scanWidth);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), scanWidth);
    saved.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packet), 64);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    // Workspace for normalization doubles as GatherMask and output storage.
    constexpr int maskWords = scanWidth/32;
    constexpr int workWords = reduceStep + chunk + maskWords + 1024 + 128 + 64 + 64;
    static_assert(workWords * sizeof(float) < 196352);
    pipe.InitBuffer(buf, workWords * sizeof(float));
    auto w = buf.Get<float>();
    auto x = w[reduceStep];
    auto mask = x[chunk].ReinterpretCast<uint8_t>();
    auto tmp = x[chunk+maskWords];
    auto extra = tmp[1024].ReinterpretCast<uint8_t>();
    auto rank = tmp[1024+128];
    auto ends = rank[64].ReinterpretCast<int32_t>();
    DataCopy(rank, saved, 64);
    PipeBarrier<PIPE_ALL>();
    const float base = rank.GetValue(62);
    int h = 0;
    while (h < 31 && rank.GetValue(2*h) > base) ++h;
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
    int keep = survivors(rank, w, tmp, m, h, p);
    int drop = m+h-keep;
    if (keep <= h) {
        // All surviving IDs are in the ranked packet, including a split
        // through a higher tied level. Preserve the selected original bits.
        if (keep < h && rank.GetValue(2*keep-2) == rank.GetValue(2*keep)) stableSplit(rank, keep, h);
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
} // namespace
extern "C" __global__ __aicore__ void moon_repair_p(GM_ADDR input, GM_ADDR output, GM_ADDR state,
                                                 GM_ADDR ps, uint32_t rows) {
    GlobalTensor<int32_t> status;
    GlobalTensor<float> p;
    status.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state), rows*8);
    p.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ps), rows);
    auto packets = state + rows*(32+scratchBytes);
    for (uint32_t r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
        if (status.GetValue(8*r)) continue;
        recover(input+r*scanWidth*4, output+r*scanWidth*4, packets+r*packetBytes, p.GetValue(r));
    }
}
extern "C" int launch_moon_combined(uint8_t *input, uint8_t *output, uint8_t *scratch, uint8_t *ks,
                              uint8_t *ps, uint32_t rows, uint32_t blocks, void *stream, uint32_t width) {
    if (!ps || rows > 128 || input == output) return -1;
    int err = launch_moon_scan(input, output, scratch, ks, ps, rows, blocks, stream, width);
    if (err) return err;
    moon_repair_p<<<blocks < rows ? blocks : rows, nullptr, stream>>>(input, output, scratch, ps, rows);
    return 0;
}
extern "C" __global__ __aicore__ void moon_repair_k(GM_ADDR input, GM_ADDR output, GM_ADDR scratch,
                                             GM_ADDR ks, uint32_t rows) {
    GlobalTensor<int32_t> status, k;
    GlobalTensor<float> src, dst, packets;
    status.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(scratch), rows*8);
    k.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ks), rows);
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input), rows*scanWidth);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output), rows*scanWidth);
    auto packet = scratch + rows*(32+scratchBytes);
    packets.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(packet), rows*2*pairs);
    TPipe pipe;
    TBuf<QuePosition::VECCALC> buf;
    pipe.InitBuffer(buf, 2*chunk*sizeof(float) + chunk/8);
    auto x = buf.Get<float>();
    auto y = x[chunk];
    auto mask = y[chunk].ReinterpretCast<uint8_t>();
    for (uint32_t r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
        if (status.GetValue(8*r)) continue;
        int limit = k.GetValue(r);
        if (limit < 1 || limit >= pairs) continue;
        float cut = packets.GetValue(2*(r*pairs + limit-1));
        for (int off = 0; off < scanWidth; off += chunk) {
            int n = scanWidth-off < chunk ? scanWidth-off : chunk;
            int pos = r*scanWidth+off;
            DataCopy(x, src[pos], n);
            PipeBarrier<PIPE_ALL>();
            CompareScalar(mask, x, cut, CMPMODE::GE, n);
            PipeBarrier<PIPE_V>();
            Select<float, uint8_t>(y, mask, x, maskValue, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dst[pos], y, n);
            PipeBarrier<PIPE_ALL>();
        }
    }
}
extern "C" int launch_moon_device(uint8_t *input, uint8_t *output, uint8_t *scratch, uint8_t *ks,
                              uint8_t *ps, uint32_t rows, uint32_t blocks, void *stream, uint32_t width) {
    if (ps) return launch_moon_combined(input, output, scratch, ks, ps, rows, blocks, stream, width);
    if (rows > 128 || input == output) return -1;
    int err = launch_moon_scan(input, output, scratch, ks, nullptr, rows, blocks, stream, width);
    if (err) return err;
    moon_repair_k<<<blocks < rows ? blocks : rows, nullptr, stream>>>(input, output, scratch, ks, rows);
    return 0;
}
