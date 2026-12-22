// SPDX-License-Identifier: Apache-2.0
// Ling 3.3 compresses only the index keys. The returned IDs address uncompressed KV.
#include "kernel_operator.h"
#include "../fused_lightning_indexer_manage/op_kernel/lightning_indexer_common.h"
#include "ling_csa.h"

using namespace AscendC;
using namespace ling_csa;

namespace {
constexpr uint32_t CUBE_COLS = 128;
constexpr uint32_t FRACTAL = 16;
constexpr uint32_t MAX_M = QUERY_TILE * HEADS;
constexpr uint32_t CUBES = 24;

template <HardEvent E>
__aicore__ inline void Fence() {
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

__aicore__ inline uint32_t Live(int32_t count, uint32_t capacity) {
    return count <= 0 ? 0U : LICommon::Min(static_cast<uint32_t>(count), capacity * RATIO);
}

__aicore__ inline void ToNz(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                           uint32_t rows, uint32_t pitch) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = DIM;
    p.srcDValue = DIM;
    p.dstNzC0Stride = pitch;
    p.dstNzNStride = 1;
    DataCopy(dst, src, p);
}
}  // namespace

// One core reuses a [query tile * heads, 128] query in L0A.
// Read the actual bound on every replay and walk only live PA pages. Each
// 512-column workspace tile is dense across the heads of all queries.
extern "C" __global__ __aicore__ void ling_csa_qk(GM_ADDR q, GM_ADDR k, GM_ADDR table, GM_ADDR visible,
                                                  GM_ADDR dots, uint32_t width, uint32_t pages,
                                                  uint32_t pageSize, uint64_t stride, uint32_t capacity,
                                                  uint32_t batch, uint32_t tableStride) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    TPipe pipe;
    GlobalTensor<int32_t> lengths, blocks;
    GlobalTensor<bfloat16_t> query, cache;
    GlobalTensor<float> product;
    const uint32_t rows = LICommon::Min(width, QUERY_TILE);
    const uint32_t req = GetBlockIdx() % batch;
    const uint32_t lane = GetBlockIdx() / batch;
    const uint32_t tiles = (capacity + KEEP - 1) / KEEP;
    lengths.SetGlobalBuffer((__gm__ int32_t*)visible + req * width);
    blocks.SetGlobalBuffer((__gm__ int32_t*)table + static_cast<uint64_t>(req) * tableStride);
    query.SetGlobalBuffer((__gm__ bfloat16_t*)q + req * width * HEADS * DIM);
    cache.SetGlobalBuffer((__gm__ bfloat16_t*)k);
    product.SetGlobalBuffer((__gm__ float*)dots + req * tiles * rows * DOTS_PER_TILE);
    uint32_t groups = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        groups = LICommon::Max(groups, Live(lengths.GetValue(row), capacity) / RATIO);
    }
    if (groups <= KEEP || lane * CUBE_COLS >= groups) {
        return;
    }

    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c1;
    pipe.InitBuffer(a1, MAX_M * DIM * sizeof(bfloat16_t));
    pipe.InitBuffer(b1, CUBE_COLS * DIM * sizeof(bfloat16_t));
    pipe.InitBuffer(a2, MAX_M * DIM * sizeof(bfloat16_t));
    pipe.InitBuffer(b2, CUBE_COLS * DIM * sizeof(bfloat16_t));
    pipe.InitBuffer(c1, MAX_M * CUBE_COLS * sizeof(float));
    auto aq = a1.Get<bfloat16_t>();
    auto bk = b1.Get<bfloat16_t>();
    auto a = a2.Get<bfloat16_t>();
    auto b = b2.Get<bfloat16_t>();
    auto c = c1.Get<float>();
    const uint32_t m = rows * HEADS;
    ToNz(aq, query, m, m);
    Fence<HardEvent::MTE2_MTE1>();
    LoadData2DParams load{};
    load.repeatTimes = DIM / FRACTAL;
    load.srcStride = m / FRACTAL;
    for (uint32_t i = 0; i < m / FRACTAL; ++i) {
        LoadData(a[i * FRACTAL * DIM], aq[i * FRACTAL * FRACTAL], load);
    }
    load.repeatTimes = CUBE_COLS * DIM / (FRACTAL * FRACTAL);
    load.srcStride = 1;
    MmadParams mm{};
    mm.m = m;
    mm.n = CUBE_COLS;
    mm.k = DIM;
    mm.cmatrixInitVal = true;
    DataCopyCO12DstParams write{};
    write.mSize = m;
    write.nSize = CUBE_COLS;
    write.dstStride = KEEP;
    write.srcStride = m;
    write.quantPre = QuantMode_t::NoQuant;
    write.nz2ndEn = true;
    write.reluPre = 1;
    SetFixpipeNz2ndFlag(1, 1, 1);

    for (uint32_t col = lane * CUBE_COLS; col < groups; col += (GetBlockNum() / batch) * CUBE_COLS) {
        // 32 and 160 both divide into 32-key fragments. Only read a
        // physical page if its logical start is inside the live prefix.
        for (uint32_t j = 0; j < CUBE_COLS;) {
            uint32_t pos = col + j;
            uint32_t offset = pos % pageSize;
            uint32_t span = LICommon::Min(pageSize - offset, CUBE_COLS - j);
            int32_t id = pos < groups ? blocks.GetValue(pos / pageSize) : 0;
            uint32_t page = id > 0 && static_cast<uint32_t>(id) < pages ? id : 0;
            ToNz(bk[j * FRACTAL], cache[page * stride + offset * DIM], span, CUBE_COLS);
            j += span;
        }
        Fence<HardEvent::MTE2_MTE1>();
        LoadData(b, bk, load);
        Fence<HardEvent::MTE1_M>();
        Mmad(c, a, b, mm);
        Fence<HardEvent::M_FIX>();
        DataCopy(product[(col / KEEP) * m * KEEP + col % KEEP], c, write);
        PipeBarrier<PIPE_ALL>();
    }
}

namespace ling_csa {
void QueryKey(void* stream, void* q, void* cache, void* blocks, void* lengths, void* scratch, uint32_t width,
              uint32_t pages, uint32_t pageSize, uint64_t pageStride, uint32_t capacity, uint32_t batch,
              uint32_t tableStride) {
    ling_csa_qk<<<CUBES, nullptr, stream>>>((uint8_t*)q, (uint8_t*)cache, (uint8_t*)blocks, (uint8_t*)lengths,
                                            (uint8_t*)scratch, width, pages, pageSize, pageStride, capacity,
                                            batch, tableStride);
}
}  // namespace ling_csa
