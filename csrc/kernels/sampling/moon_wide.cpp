// SPDX-License-Identifier: Apache-2.0
#include "moon_common.h"

using namespace AscendC;
using namespace moon;
namespace {
constexpr int pairs = 160;
constexpr int scratchWords = 4096;
constexpr uint32_t scratchBytes = scratchWords * sizeof(float);
// Unified buffer offsets in 32-bit words. Sort records contain a score and an ID.
constexpr int vectorWords = 64;
constexpr int scanBufferWords = groupCount;
constexpr int finishBufferWords = 24576;
constexpr int gatherSize = 2048;
constexpr int sortWords = 2 * scratchWords;
constexpr int mergeWords = 4 * pairs * 2;  // Four sorted lists of (score, ID).
constexpr int sortOffset = scratchWords;  // The leading words hold token IDs.
constexpr int mergeOffset = sortOffset + sortWords;
constexpr int groupsOffset = mergeOffset + sortWords;
constexpr int rankedOffset = groupsOffset + mergeWords;
constexpr int statusOffset = rankedOffset + mergeWords;
// Gather reuses the second sort buffer for up to four merged runs.
static_assert(5 * gatherSize <= mergeOffset && 4 * mergeWords <= sortWords);
static_assert(statusOffset + statusWords <= finishBufferWords && span <= rankedOffset);
static_assert(lanes * groupCount == scratchWords && span <= 16384);
__aicore__ inline void rankLane(int lane, ScanQueue& in, LocalTensor<float> peaks) {
    auto scores = in.DeQue<float>();
    int padded = fullStripes(lane) * stripeSize;
    if (padded < stepSize) Duplicate(scores[padded], maskValue, stepSize - padded);
    PipeBarrier<PIPE_V>();
    WholeReduceMax(peaks, scores, groupSize, groupCount, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    PipeBarrier<PIPE_V>();
    in.FreeTensor(scores);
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
        rankLane(j % lanes, in, rankedPairs);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        uint32_t row = (j / lanes) * scratchWords;
        DataCopy(ws[row + (j % lanes) * groupCount], rankedPairs, groupCount);
    }
}
__aicore__ inline uint32_t selectCount(LocalTensor<float> t, float bound,
                                      LocalTensor<float> ascendingScores, LocalTensor<float> weights,
                                      int k, float p, bool hasP) {
    if (k < 1 || k > 128 || (hasP && !(p > 0.f && p <= 1.f))) return 0;
    float cutoff = t.GetValue(2 * (k - 1));
    if (!(cutoff > bound)) return 0;
    while (k < pairs && t.GetValue(2 * k) == cutoff) ++k;
    const bool hasLowerWitness = k < pairs;
    if (!hasLowerWitness) return 0;
    if (!hasP) return k;
    uint32_t count = shortCount<4 * vectorWords>(t, ascendingScores, weights, k, p);
    if (count && count < k && t.GetValue(2 * count - 2) == t.GetValue(2 * count))
        stableSplit<pairs>(t, count, k);
    return count;
}

__aicore__ inline void merge160(LocalTensor<float> dst, LocalTensor<float> src, int step) {
    const uint16_t lens[4] = {pairs, pairs, pairs, pairs};
    MrgSort(dst, MrgSortSrcList<float>(src, src[step], src[step*2], src[step*3]),
            MrgSort4Info(lens, false, 15, 1));
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void gatherRank(GM_ADDR input, int k, LocalTensor<float> groups,
                                  TQue<QuePosition::VECIN, 1>& gather, LocalTensor<float> work,
                                  LocalTensor<float> ranked) {
    GlobalTensor<float> src;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(input), scanWidth);
    auto ids = work.ReinterpretCast<uint32_t>();
    auto sorted = work[gatherSize];
    auto merged = sorted[2*gatherSize];
    auto runs = work[mergeOffset];
    for (int first = 0; first < k; first += 32) {
        auto scores = gather.AllocTensor<float>();
        int n = 0;
        for (int j = first; j < first+32 && j < k; ++j) {
            if (groups.GetValue(2*j) == maskValue) break;
            uint32_t code = groups.ReinterpretCast<uint32_t>().GetValue(2*j+1);
            uint32_t g = code % groupCount;
            uint32_t group = (g / groupsPerStripe * lanes + code / groupCount) * groupsPerStripe + g % groupsPerStripe;
            DataCopy(scores[n], src[group*groupSize], groupSize);
            CreateVecIndex(ids[n].ReinterpretCast<int32_t>(), int32_t(group*groupSize), groupSize);
            n += groupSize;
        }
        gather.EnQue(scores);
        auto live = gather.DeQue<float>();
        if (n < gatherSize) {
            Duplicate(live[n], maskValue, gatherSize-n);
            Duplicate(ids[n], uint32_t(0), gatherSize-n);
        }
        PipeBarrier<PIPE_ALL>();
        Sort32(sorted, live, ids, 64);
        PipeBarrier<PIPE_V>();
        mergeFour<32,16>(merged, sorted);
        mergeFour<128,4>(sorted, merged);
        merge160(runs[(first/32)*mergeWords], sorted, 1024);
        PipeBarrier<PIPE_ALL>();
        gather.FreeTensor(live);
    }
    int nr = (k+31)/32;
    if (nr == 1) {
        DataCopy(ranked, runs, 2*pairs);
    } else {
        const uint16_t sizes[4] = {pairs,pairs,uint16_t(nr >= 3 ? pairs : 0),uint16_t(nr == 4 ? pairs : 0)};
        MrgSort(ranked, MrgSortSrcList<float>(runs,runs[mergeWords],runs[2*mergeWords],runs[3*mergeWords]),
                MrgSort4Info(sizes,false,(1 << nr)-1,1));
    }
    PipeBarrier<PIPE_ALL>();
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
    constexpr uint32_t tmpBytes = finishBufferWords * sizeof(float);
    constexpr uint32_t gatherBytes = gatherSize * sizeof(float);
    static_assert(scratchBytes + tmpBytes + gatherBytes <= ubBytes);
    pipe.InitBuffer(in, 1, scratchBytes);
    pipe.InitBuffer(tmp, tmpBytes);
    TQue<QuePosition::VECIN, 1> gather;
    pipe.InitBuffer(gather, 1, gatherBytes);
    auto work = tmp.Get<float>();
    auto flag = work[statusOffset];
    if (k < 1 || k > 128) {
        if (!lane) {
            GlobalTensor<uint32_t> code;
            code.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t *>(status), statusWords);
            Duplicate(flag.ReinterpretCast<uint32_t>(), uint32_t(0), statusWords);
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(code, flag.ReinterpretCast<uint32_t>(), statusWords);
        }
        return;
    }
    auto ids = work.ReinterpretCast<int32_t>();
    auto a = work[sortOffset];
    auto b = work[mergeOffset];
    auto groups = work[groupsOffset];
    auto ranked = work[rankedOffset];
    auto outputTile = work;
    auto load = in.AllocTensor<float>();
    DataCopy(load, ws, scratchWords);
    in.EnQue(load);
    CreateVecIndex(ids, int32_t(0), scratchWords);
    PipeBarrier<PIPE_ALL>();
    auto data = in.DeQue<float>();
    Sort32(a, data, ids.ReinterpretCast<uint32_t>(), 128);
    PipeBarrier<PIPE_V>();
    mergeFour<32,32>(b,a);
    mergeFour<128,8>(a,b);
    merge160(b,a,1024);
    merge160(b[mergeWords],a[sortWords/2],1024);
    const uint16_t lens[4] = {pairs,pairs,0,0};
    MrgSort(groups,MrgSortSrcList<float>(b,b[mergeWords],b,b),MrgSort4Info(lens,false,3,1));
    PipeBarrier<PIPE_ALL>();
    const float bound = groups.GetValue(2*k);
    gatherRank(input,k,groups,gather,work,ranked);
    uint32_t count = selectCount(ranked,bound,work,work[2048],k,p,hasP);
    PipeBarrier<PIPE_ALL>();
    if (!count) ranked.SetValue(2*pairs-2,ranked.GetValue(2*k-2));
    Duplicate(outputTile,maskValue,span);
    PipeBarrier<PIPE_ALL>();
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
extern "C" __global__ __aicore__ void moon_wide_device_scan(GM_ADDR input, GM_ADDR scratch, uint32_t rows) {
    scanStream(input, scratch, rows);
}
extern "C" __global__ __aicore__ void moon_wide_device_finish(GM_ADDR input, GM_ADDR scratch, GM_ADDR output, GM_ADDR status,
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
extern "C" int launch_moon_wide_scan(uint8_t *input, uint8_t *output, uint8_t *status, uint8_t *ks,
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
    moon_wide_device_scan<<<blocks, nullptr, stream>>>(input, scratch, rows);
    moon_wide_device_finish<<<finishBlocks, nullptr, stream>>>(input, scratch, output, status, ks, ps ? ps : ks,
                                                   rows, writers, ps != nullptr);
    return 0;
}
namespace {
constexpr int packetBytes = pairs * 2 * sizeof(float);
static_assert(scratchBytes + 32 + packetBytes == 17696);
} // namespace
extern "C" __global__ __aicore__ void moon_wide_repair_p(GM_ADDR input, GM_ADDR output, GM_ADDR state,
                                                 GM_ADDR ps, uint32_t rows) {
    GlobalTensor<int32_t> status;
    GlobalTensor<float> p;
    status.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state), rows*8);
    p.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ps), rows);
    auto packets = state + rows*(32+scratchBytes);
    for (uint32_t r = GetBlockIdx(); r < rows; r += GetBlockNum()) {
        if (status.GetValue(8*r)) continue;
        recover<pairs, 128>(input+r*scanWidth*4, output+r*scanWidth*4, packets+r*packetBytes, p.GetValue(r));
    }
}
extern "C" int launch_moon_wide_combined(uint8_t *input, uint8_t *output, uint8_t *scratch, uint8_t *ks,
                              uint8_t *ps, uint32_t rows, uint32_t blocks, void *stream, uint32_t width) {
    if (!ps || rows > 128 || input == output) return -1;
    int err = launch_moon_wide_scan(input, output, scratch, ks, ps, rows, blocks, stream, width);
    if (err) return err;
    moon_wide_repair_p<<<blocks < rows ? blocks : rows, nullptr, stream>>>(input, output, scratch, ps, rows);
    return 0;
}
extern "C" __global__ __aicore__ void moon_wide_repair_k(GM_ADDR input, GM_ADDR output, GM_ADDR scratch,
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
        if (limit < 1 || limit > 128) continue;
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
extern "C" int launch_moon_wide_device(uint8_t *input, uint8_t *output, uint8_t *scratch, uint8_t *ks,
                              uint8_t *ps, uint32_t rows, uint32_t blocks, void *stream, uint32_t width) {
    if (ps) return launch_moon_wide_combined(input, output, scratch, ks, ps, rows, blocks, stream, width);
    if (rows > 128 || input == output) return -1;
    int err = launch_moon_wide_scan(input, output, scratch, ks, nullptr, rows, blocks, stream, width);
    if (err) return err;
    moon_wide_repair_k<<<blocks < rows ? blocks : rows, nullptr, stream>>>(input, output, scratch, ks, rows);
    return 0;
}
