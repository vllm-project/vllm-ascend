// SPDX-License-Identifier: Apache-2.0
// Ling 3.3 compresses only the index keys. The returned IDs address uncompressed KV.
#include "ling_csa_emit.h"

using namespace AscendC;
using namespace ling_csa;

namespace {
constexpr uint32_t VECTORS = 48;

__aicore__ inline uint32_t Live(int32_t count, uint32_t capacity) {
    return count <= 0 ? 0U : LICommon::Min(static_cast<uint32_t>(count), capacity * RATIO);
}

}  // namespace

// AIV workers multiply the signed head gates after ReLU, reduce in FP32,
// mask each row at its own causal boundary and sort 512-element runs.
extern "C" __global__ __aicore__ void ling_csa_runs(GM_ADDR dots, GM_ADDR weights, GM_ADDR visible,
                                                    GM_ADDR pairs, uint32_t width, uint32_t capacity, uint32_t batch) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<int32_t> lengths;
    GlobalTensor<float> product, gates, runs;
    lengths.SetGlobalBuffer((__gm__ int32_t*)visible);
    product.SetGlobalBuffer((__gm__ float*)dots);
    gates.SetGlobalBuffer((__gm__ float*)weights);
    runs.SetGlobalBuffer((__gm__ float*)pairs);
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, (DOTS_PER_TILE + HEADS * 9 + 6 * KEEP) * sizeof(float));
    auto data = ub.Get<float>();
    auto weight = data[DOTS_PER_TILE];
    auto broad = weight[HEADS];
    auto values = broad[HEADS * 8];
    auto ids = values[KEEP].ReinterpretCast<int32_t>();
    auto sorted = values[2 * KEEP];
    auto temp = values[4 * KEEP];
    const uint32_t tiles = (capacity + KEEP - 1) / KEEP;
    const uint32_t tileRows = LICommon::Min(width, QUERY_TILE);
    const uint32_t rows = batch * tileRows;
    const uint32_t lanes = GetBlockNum() / rows;
    if (GetBlockIdx() < lanes * rows) {
        uint32_t row = GetBlockIdx() % rows;
        uint32_t req = row / tileRows;
        uint32_t query = req * width + row % tileRows;
        uint32_t groups = Live(lengths.GetValue(query), capacity) / RATIO;
        if (groups <= KEEP) {
            return;
        }
        DataCopy(weight, gates[query * HEADS], HEADS);
        Fence<HardEvent::MTE2_V>();
        Brcb(broad, weight, HEADS / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t tile = GetBlockIdx() / rows; tile * KEEP < groups; tile += lanes) {
            const uint32_t start = tile * KEEP;
            const uint32_t live = LICommon::Min(KEEP, groups - start);
            DataCopy(data, product[((req * tiles + tile) * tileRows + row % tileRows) * DOTS_PER_TILE], DOTS_PER_TILE);
            Fence<HardEvent::MTE2_V>();
            ScoreRun(data, broad, values, ids, sorted, temp, start, live);
            Fence<HardEvent::V_MTE3>();
            DataCopy(runs[(row * tiles + tile) * PAIRS_PER_TILE], sorted, PAIRS_PER_TILE);
            PipeBarrier<PIPE_ALL>();
        }
    }
}

// Merge consecutive runs, always giving the earlier list priority on
// equal scores. Once K winners survive, no later merge needs the losers.
extern "C" __global__ __aicore__ void ling_csa_merge(GM_ADDR pairs, GM_ADDR visible, GM_ADDR output,
                                                     uint32_t capacity, uint32_t width) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<int32_t> lengths, tokens;
    GlobalTensor<float> runs;
    lengths.SetGlobalBuffer((__gm__ int32_t*)visible);
    tokens.SetGlobalBuffer((__gm__ int32_t*)output);
    runs.SetGlobalBuffer((__gm__ float*)pairs);
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * KEEP * sizeof(float));
    auto ids = ub.Get<float>();
    auto work = ids[KEEP];
    uint32_t row = GetBlockIdx();
    uint32_t tileRows = LICommon::Min(width, QUERY_TILE);
    uint32_t query = (row / tileRows) * width + row % tileRows;
    uint32_t count = Live(lengths.GetValue(query), capacity);
    uint32_t groups = count / RATIO;
    if (groups > KEEP) {
        uint32_t base = row * ((capacity + KEEP - 1) / KEEP) * PAIRS_PER_TILE;
        auto best = work;
        auto incoming = work[PAIRS_PER_TILE];
        auto tmp = work[2 * PAIRS_PER_TILE];
        DataCopy(best, runs[base], PAIRS_PER_TILE);
        for (uint32_t first = KEEP; first < groups; first += KEEP) {
            DataCopy(incoming, runs[base + first * 2], PAIRS_PER_TILE);
            Fence<HardEvent::MTE2_V>();
            LIServiceVec::MergeSortExistingFirst(best, KEEP, incoming, KEEP, tmp);
            Fence<HardEvent::V_MTE2>();
        }
        auto index = work[4 * PAIRS_PER_TILE].ReinterpretCast<uint32_t>();
        LIServiceVec::ExtractIndex(index, best.ReinterpretCast<uint32_t>(), KEEP);
        Cast(ids, index.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, KEEP);
        PipeBarrier<PIPE_V>();
    }
    Emit(ids, work, tokens[query * TOKENS], count, false);
}

extern "C" __global__ __aicore__ void ling_csa_pack(GM_ADDR groups, GM_ADDR positions, GM_ADDR output,
                                                    uint32_t rows, uint32_t grouped) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<float> selected;
    GlobalTensor<int64_t> pos;
    GlobalTensor<int32_t> tokens;
    selected.SetGlobalBuffer((__gm__ float*)groups);
    pos.SetGlobalBuffer((__gm__ int64_t*)positions);
    tokens.SetGlobalBuffer((__gm__ int32_t*)output);
    TBuf<TPosition::VECCALC> ub;
    pipe.InitBuffer(ub, 16 * KEEP * sizeof(float));
    auto ids = ub.Get<float>();
    for (uint32_t row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        int64_t p = pos.GetValue(row);
        uint32_t count = p < 0 ? 0 : LICommon::Min(p, static_cast<int64_t>(RATIO * MAX_GROUPS - 1)) + 1;
        if (count / RATIO > KEEP) {
            DataCopy(ids, selected[row * KEEP], KEEP);
            Fence<HardEvent::MTE2_V>();
        }
        Emit(ids, ids[KEEP], tokens[row * (grouped ? KEEP + 1 : TOKENS)], count, grouped);
        PipeBarrier<PIPE_ALL>();
    }
}

namespace ling_csa {
void Decode(void* stream, void* query, void* weights, void* cache, void* table, void* visible,
            void* scratch, void* output, uint32_t requests, uint32_t width, uint32_t pages,
            uint32_t pageSize, uint64_t pageStride, uint32_t tableStride, uint32_t capacity) {
    const uint32_t tiles = (capacity + KEEP - 1) / KEEP;
    const uint32_t lanes = requests < WAVE ? requests : WAVE;
    const uint32_t tileRows = width < QUERY_TILE ? width : QUERY_TILE;
    auto pairs = static_cast<float*>(scratch) + lanes * tileRows * tiles * DOTS_PER_TILE;
    for (uint32_t req = 0; req < requests; req += WAVE) {
        const uint32_t batch = requests - req < WAVE ? requests - req : WAVE;
        auto blocks = static_cast<int32_t*>(table) + static_cast<uint64_t>(req) * tableStride;
        // Input and output preserve the original query stride. Only the
        // scratch is compacted across the current requests and query rows.
        for (uint32_t first = 0; first < width; first += tileRows) {
            const uint32_t row = req * width + first;
            auto q = static_cast<uint16_t*>(query) + row * HEADS * DIM;
            auto gate = static_cast<float*>(weights) + row * HEADS;
            auto lengths = static_cast<int32_t*>(visible) + row;
            auto tokens = static_cast<int32_t*>(output) + row * TOKENS;
            QueryKey(stream, q, cache, blocks, lengths, scratch, width, pages, pageSize, pageStride, capacity, batch,
                     tableStride);
            ling_csa_runs<<<VECTORS, nullptr, stream>>>((uint8_t*)scratch, (uint8_t*)gate, (uint8_t*)lengths,
                                                        (uint8_t*)pairs, width, capacity, batch);
            ling_csa_merge<<<batch * tileRows, nullptr, stream>>>((uint8_t*)pairs, (uint8_t*)lengths, (uint8_t*)tokens,
                                                                 capacity, width);
        }
    }
}

void Pack(void* stream, void* groups, void* positions, void* output, uint32_t rows, bool grouped) {
    uint32_t blocks = rows < VECTORS ? rows : VECTORS;
    ling_csa_pack<<<blocks, nullptr, stream>>>((uint8_t*)groups, (uint8_t*)positions, (uint8_t*)output, rows, grouped);
}
}  // namespace ling_csa
