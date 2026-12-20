// SPDX-License-Identifier: Apache-2.0
#include "moon_common.h"

using namespace AscendC;
using namespace moon;
namespace {
constexpr int deviceTiles = 8;
constexpr int deviceSpan = scanWidth / deviceTiles;
constexpr int pairs = 32;
constexpr int pairWords = lanes * pairs * 2;
constexpr int scratchWords = pairWords;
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
constexpr int finishBufferWords = tileOffset + deviceSpan;
static_assert(scratchBytes <= 9216 && deviceSpan % dmaWords == 0 && scanWidth % deviceTiles == 0);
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
    Duplicate(outputTile, maskValue, deviceSpan);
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
    for (int tile = lane; count && tile < deviceTiles; tile += writers) {
        int start = tile * deviceSpan;
        if (tile != lane) {
            // Finish reading the previous DMA source before reusing it.
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            Duplicate(outputTile, maskValue, deviceSpan);
            SetFlag<HardEvent::V_S>(0);
            WaitFlag<HardEvent::V_S>(0);
        }
        for (int i = 0; i < count; i++) {
            uint32_t off = ranked.ReinterpretCast<uint32_t>().GetValue(2 * i + 1) - start;
            if (off < deviceSpan)
                outputTile.SetValue(off, ranked.GetValue(i * 2));
        }
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        DataCopy(dst[start], outputTile, deviceSpan);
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
    if (capacity > deviceTiles) capacity = deviceTiles;
    uint32_t tiles = (deviceTiles + capacity - 1) / capacity;
    uint32_t writers = (deviceTiles + tiles - 1) / tiles;
    uint32_t finishBlocks = blocks < writers * rows ? blocks : writers * rows;
    moon_device_scan<<<blocks, nullptr, stream>>>(input, scratch, rows);
    moon_device_finish<<<finishBlocks, nullptr, stream>>>(input, scratch, output, status, ks, ps ? ps : ks,
                                                   rows, writers, ps != nullptr);
    return 0;
}
namespace {
constexpr int packetBytes = pairs * 2 * sizeof(float);
static_assert(scratchBytes + 32 + packetBytes <= 9216);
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
        recover<pairs, 31>(input+r*scanWidth*4, output+r*scanWidth*4, packets+r*packetBytes, p.GetValue(r));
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
