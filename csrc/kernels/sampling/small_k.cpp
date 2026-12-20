// SPDX-License-Identifier: Apache-2.0
#include "moon_common.h"

using namespace AscendC;
using namespace moon;

namespace {
constexpr int pairs = 32;
constexpr int pairWords = lanes * pairs * 2;
constexpr int scratchWords = pairWords + lanes * dmaWords;
constexpr uint32_t scratchBytes = scratchWords * sizeof(float);

// Unified buffer offsets in 32-bit words. Sort records contain a score and an ID.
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
static_assert(scratchBytes == 9216 && span <= 16384);
__aicore__ inline float rankLane(int lane, ScanQueue& in, LocalTensor<float> rankedPairs) {
    auto mergedGroups = rankedPairs[scanMergeOffset];
    auto selectedScores = rankedPairs[scoresOffset];
    auto ids = rankedPairs[idsOffset].ReinterpretCast<int32_t>();
    auto peaks = rankedPairs[peaksOffset];
    auto groupIndices = rankedPairs[indicesOffset].ReinterpretCast<int32_t>();
    auto rankedPeaks = rankedPairs[rankedPeaksOffset];
    CreateVecIndex(groupIndices, int32_t(0), groupCount);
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
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    for (int j = 0; j < selectedGroups; j++) {
        int g = rankedPeaks.ReinterpretCast<uint32_t>().GetValue(2 * j + 1);
        DataCopy(selectedScores[j * groupSize], scores[g * groupSize], groupSize);
        int group = (g / groupsPerStripe * lanes + lane) * groupsPerStripe + g % groupsPerStripe;
        Adds(ids[j * groupSize], groupIndices, int32_t(group * groupSize), groupSize);
    }
    PipeBarrier<PIPE_V>();
    Sort32(rankedPairs, selectedScores, ids.ReinterpretCast<uint32_t>(), 16);
    PipeBarrier<PIPE_V>();
    mergeFour<32, 4>(mergedGroups, rankedPairs);
    const uint16_t lens[4] = {32, 32, 32, 32};
    MrgSort(rankedPairs, MrgSortSrcList<float>(mergedGroups, mergedGroups[256], mergedGroups[512], mergedGroups[768]),
            MrgSort4Info(lens, false, 15, 1));
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
    in.FreeTensor(scores);
    return rankedPeaks.GetValue(2 * selectedGroups);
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
        Duplicate(bound, omittedGroupMax, dmaWords);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        uint32_t row = (j / lanes) * scratchWords;
        DataCopy(ws[row + (j % lanes) * 2 * pairs], rankedPairs, 2 * pairs);
        DataCopy(ws[row + pairWords + (j % lanes) * dmaWords], bound, dmaWords);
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
        stableSplit<pairs>(t, count, k);
    return count;
}

__aicore__ inline void finishLane(GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
                                  int lane, int writers, int k, float p, bool hasP) {
    GlobalTensor<float> ws, dst;
    ws.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(scratch), scratchWords);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(output), scanWidth);
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> in;
    TBuf<QuePosition::VECCALC> tmp;
    pipe.InitBuffer(in, 1, scratchBytes);
    pipe.InitBuffer(tmp, finishBufferWords * sizeof(float));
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

extern "C" __global__ __aicore__ void moon_scan(GM_ADDR input, GM_ADDR scratch, uint32_t rows) {
    scanStream(input, scratch, rows);
}

extern "C" __global__ __aicore__ void moon_finish(GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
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
        finishLane(scratch + uint64_t(r) * scratchBytes, output + r * rowBytes,
                   status + r * statusWords * sizeof(uint32_t), j % writers, writers, limit, prob, hasP != 0);
    }
}

// Return -1 before enqueue on invalid metadata. Callers must also check each row's status.
extern "C" int launch_moon_filter(uint8_t *input, uint8_t *output, uint8_t *status, uint8_t *ks,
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
    moon_scan<<<blocks, nullptr, stream>>>(input, scratch, rows);
    moon_finish<<<finishBlocks, nullptr, stream>>>(scratch, output, status, ks, ps ? ps : ks,
                                                   rows, writers, ps != nullptr);
    return 0;
}
