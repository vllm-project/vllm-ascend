// SPDX-License-Identifier: Apache-2.0
// The Cube and its two Vector workers scan the same immutable device flags.
// Each repaired pair uses a two-slot ring. Neither row count nor row IDs cross the host.
#include "ling_csa_select.h"

using namespace AscendC;
using namespace ling_csa;

namespace {
constexpr uint32_t M = 2 * HEADS;
constexpr uint32_t N = 128;
constexpr uint32_t F = 16;
constexpr uint32_t AVAILABLE = 2;
constexpr uint32_t READY = 3;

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

struct RepairCube {
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a2;
    TBuf<TPosition::B2> b2;
    TBuf<TPosition::CO1> c1;
    GlobalTensor<bfloat16_t> q, cache;
    GlobalTensor<int32_t> table;

    __aicore__ inline void Init(TPipe& pipe, GM_ADDR query, GM_ADDR bank, GM_ADDR blocks) {
        q.SetGlobalBuffer((__gm__ bfloat16_t*)query);
        cache.SetGlobalBuffer((__gm__ bfloat16_t*)bank);
        table.SetGlobalBuffer((__gm__ int32_t*)blocks);
        pipe.InitBuffer(a1, M * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(b1, N * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(a2, M * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(b2, N * DIM * sizeof(bfloat16_t));
        pipe.InitBuffer(c1, M * N * sizeof(float));
        SetFixpipeNz2ndFlag(1, 1, 1);
    }

    __aicore__ inline void Run(uint32_t row0, uint32_t row1, uint32_t groups, uint32_t pages,
                               uint32_t pageSize, uint64_t stride, GlobalTensor<float> ring, uint32_t& seq) {
        auto aq = a1.Get<bfloat16_t>();
        auto bk = b1.Get<bfloat16_t>();
        auto a = a2.Get<bfloat16_t>();
        auto b = b2.Get<bfloat16_t>();
        auto c = c1.Get<float>();
        ToNz(aq, q[row0 * HEADS * DIM], HEADS, M);
        ToNz(aq[HEADS * F], q[row1 * HEADS * DIM], HEADS, M);
        Fence<HardEvent::MTE2_MTE1>();
        LoadData2DParams load{};
        load.repeatTimes = DIM / F;
        load.srcStride = M / F;
        for (uint32_t i = 0; i < M / F; ++i) {
            LoadData(a[i * F * DIM], aq[i * F * F], load);
        }
        load.repeatTimes = N * DIM / (F * F);
        load.srcStride = 1;
        MmadParams mm{};
        mm.m = M;
        mm.n = N;
        mm.k = DIM;
        mm.cmatrixInitVal = true;
        DataCopyCO12DstParams write{};
        write.mSize = M;
        write.nSize = N;
        write.dstStride = KEEP;
        write.srcStride = M;
        write.quantPre = QuantMode_t::NoQuant;
        write.nz2ndEn = true;
        write.reluPre = 1;
        for (uint32_t start = 0; start < groups; start += KEEP, ++seq) {
            CrossCoreWaitFlag(AVAILABLE);
            for (uint32_t off = 0; off < KEEP; off += N) {
                for (uint32_t j = 0; j < N;) {
                    uint32_t pos = start + off + j;
                    uint32_t offset = pos % pageSize;
                    uint32_t span = LICommon::Min(pageSize - offset, N - j);
                    int32_t id = pos < groups ? table.GetValue(pos / pageSize) : 0;
                    uint32_t page = id < 0 ? 0U : LICommon::Min(static_cast<uint32_t>(id), pages - 1);
                    ToNz(bk[j * F], cache[page * stride + offset * DIM], span, N);
                    j += span;
                }
                Fence<HardEvent::MTE2_MTE1>();
                LoadData(b, bk, load);
                Fence<HardEvent::MTE1_M>();
                Mmad(c, a, b, mm);
                Fence<HardEvent::M_FIX>();
                DataCopy(ring[(seq % REPAIR_BUFFERS) * M * KEEP + off], c, write);
                PipeBarrier<PIPE_ALL>();
            }
            CrossCoreSetFlag<2, PIPE_FIX>(READY);
        }
    }
};

struct RepairVector {
    TBuf<TPosition::VECCALC> ub;
    GlobalTensor<float> gates, output;
    GlobalTensor<int32_t> packed;

    __aicore__ inline void Init(TPipe& pipe, GM_ADDR weights, GM_ADDR keys) {
        gates.SetGlobalBuffer((__gm__ float*)weights);
        output.SetGlobalBuffer((__gm__ float*)keys);
        packed.SetGlobalBuffer((__gm__ int32_t*)keys);
        pipe.InitBuffer(ub, (DOTS_PER_TILE + HEADS * 9 + 14 * KEEP) * sizeof(float));
        for (uint32_t i = 0; i < REPAIR_BUFFERS; ++i) {
            CrossCoreSetFlag<2, PIPE_MTE2>(AVAILABLE);
        }
    }

    template <bool Pack>
    __aicore__ inline void Run(uint32_t row, uint32_t groups, uint32_t limit, GlobalTensor<float> ring,
                               uint32_t& seq, GlobalTensor<int64_t> pos) {
        auto data = ub.Get<float>();
        auto weight = data[DOTS_PER_TILE];
        auto broad = weight[HEADS];
        auto values = broad[HEADS * 8];
        auto ids = values[KEEP].ReinterpretCast<int32_t>();
        auto sorted = values[2 * KEEP];
        auto temp = values[4 * KEEP];
        auto best = values[10 * KEEP];
        DataCopy(weight, gates[row * HEADS], HEADS);
        Fence<HardEvent::MTE2_V>();
        Brcb(broad, weight, HEADS / 8, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t start = 0; start < limit; start += KEEP, ++seq) {
            CrossCoreWaitFlag(READY);
            if (start < groups) {
                DataCopy(data, ring[(seq % REPAIR_BUFFERS) * M * KEEP], DOTS_PER_TILE);
            }
            CrossCoreSetFlag<2, PIPE_MTE2>(AVAILABLE);
            if (start >= groups) {
                continue;
            }
            Fence<HardEvent::MTE2_V>();
            ScoreRun(data, broad, values, ids, sorted, temp, start, LICommon::Min(KEEP, groups - start));
            PipeBarrier<PIPE_V>();
            if (start == 0) {
                DataCopy(best, sorted, PAIRS_PER_TILE);
                PipeBarrier<PIPE_V>();
            } else {
                LIServiceVec::MergeSortExistingFirst(best, KEEP, sorted, KEEP, temp);
            }
            Fence<HardEvent::V_MTE2>();
        }
        if (groups > KEEP) {
            LIServiceVec::ExtractIndex(ids.ReinterpretCast<uint32_t>(), best.ReinterpretCast<uint32_t>(), KEEP);
            Cast(values, ids, RoundMode::CAST_NONE, KEEP);
            if constexpr (Pack) {
                PipeBarrier<PIPE_V>();
                Emit(values, data, packed[row * (KEEP + 1)],
                     static_cast<uint32_t>(pos.GetValue(row) + 1), true);
            } else {
                Fence<HardEvent::V_MTE3>();
                DataCopy(output[row * KEEP], values, KEEP);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
};

__aicore__ inline uint32_t Count(int64_t position, uint32_t capacity) {
    return position < 0 ? 0 : (LICommon::Min(position, static_cast<int64_t>(capacity * RATIO - 1)) + 1) / RATIO;
}
template <bool Pack>
__aicore__ inline uint32_t Next(uint32_t row) {
    if constexpr (Pack) {
        return row + 1 + ((row + 1) % CORE_ROWS == 0 ? (REPAIR_CORES - 1) * CORE_ROWS : 0);
    }
    return row + REPAIR_CORES;
}

template <bool Pack>
__aicore__ inline void Process(GM_ADDR query, GM_ADDR weights, GM_ADDR cache, GM_ADDR table, GM_ADDR positions,
                               GM_ADDR flags, GM_ADDR keys, GM_ADDR scratch, uint32_t rows, uint32_t pages,
                               uint32_t pageSize, uint64_t stride, uint32_t columns, GM_ADDR ids,
                               GM_ADDR values, GM_ADDR length) {
    TPipe pipe;
    GlobalTensor<int32_t> repair;
    GlobalTensor<int64_t> pos;
    GlobalTensor<float> ring;
    repair.SetGlobalBuffer((__gm__ int32_t*)flags);
    pos.SetGlobalBuffer((__gm__ int64_t*)positions);
    RepairCube cube;
    RepairVector vec;
    uint32_t core = GetBlockIdx();
    if ASCEND_IS_AIC {
        cube.Init(pipe, query, cache, table);
    } else {
        core /= 2;
        vec.Init(pipe, weights, keys);
    }
    if constexpr (Pack) {
        // Both AIVs publish their disjoint flag slices before any core in
        // this trio scans them. No other Cube can own a row in those slices.
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(CHECK_FINISHED);
            CrossCoreSetFlag<2, PIPE_FIX>(MASK_READY);
        } else {
            CheckAndPack(vec.ub.Get<float>(), ids, values, length, keys, pos, repair,
                         rows, core, GetBlockIdx() % 2);
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<2, PIPE_MTE3>(CHECK_FINISHED);
            CrossCoreWaitFlag(MASK_READY);
        }
        PipeBarrier<PIPE_ALL>();
    }
    ring.SetGlobalBuffer((__gm__ float*)scratch + core * REPAIR_BUFFERS * M * KEEP);
    uint32_t seq = 0;
    uint32_t capacity = columns * pageSize;
    for (uint32_t next = Pack ? core * CORE_ROWS : core; next < rows;) {
        while (next < rows && repair.GetValue(next) == 0) {
            next = Next<Pack>(next);
        }
        if (next >= rows) {
            break;
        }
        uint32_t first = next;
        next = Next<Pack>(next);
        while (next < rows && repair.GetValue(next) == 0) {
            next = Next<Pack>(next);
        }
        bool paired = next < rows;
        uint32_t second = paired ? next : first;
        next = Next<Pack>(next);
        uint32_t n0 = Count(pos.GetValue(first), capacity);
        uint32_t n1 = paired ? Count(pos.GetValue(second), capacity) : 0U;
        uint32_t limit = LICommon::Max(n0, n1);
        if ASCEND_IS_AIC {
            cube.Run(first, second, limit, pages, pageSize, stride, ring, seq);
        } else {
            uint32_t lane = GetBlockIdx() % 2;
            vec.Run<Pack>(lane ? second : first, lane ? n1 : n0, limit, ring[lane * DOTS_PER_TILE], seq, pos);
        }
    }
    if ASCEND_IS_AIC {
        for (uint32_t i = 0; i < REPAIR_BUFFERS; ++i) {
            CrossCoreWaitFlag(AVAILABLE);
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void ling_csa_repair(GM_ADDR query, GM_ADDR weights, GM_ADDR cache, GM_ADDR table,
                                                      GM_ADDR positions, GM_ADDR flags, GM_ADDR keys, GM_ADDR scratch,
                                                      uint32_t rows, uint32_t pages, uint32_t pageSize,
                                                      uint64_t stride, uint32_t columns) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Process<false>(query, weights, cache, table, positions, flags, keys, scratch, rows, pages, pageSize, stride,
                   columns, nullptr, nullptr, nullptr);
}

extern "C" __global__ __aicore__ void ling_csa_select(GM_ADDR query, GM_ADDR weights, GM_ADDR cache, GM_ADDR table,
                                                      GM_ADDR positions, GM_ADDR ids, GM_ADDR values, GM_ADDR length,
                                                      GM_ADDR flags, GM_ADDR output, GM_ADDR scratch,
                                                      uint32_t rows, uint32_t pages, uint32_t pageSize,
                                                      uint64_t stride, uint32_t columns) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Process<true>(query, weights, cache, table, positions, flags, output, scratch, rows, pages, pageSize, stride,
                  columns, ids, values, length);
}

namespace ling_csa {
void Select(void* stream, void* q, void* weights, void* cache, void* table, void* positions,
            void* ids, void* values, void* length, void* flags, void* out, void* scratch, uint32_t rows,
            uint32_t pages, uint32_t pageSize, uint64_t stride, uint32_t columns) {
    ling_csa_select<<<REPAIR_CORES, nullptr, stream>>>((uint8_t*)q, (uint8_t*)weights, (uint8_t*)cache,
        (uint8_t*)table, (uint8_t*)positions, (uint8_t*)ids, (uint8_t*)values, (uint8_t*)length,
        (uint8_t*)flags, (uint8_t*)out, (uint8_t*)scratch, rows, pages, pageSize, stride, columns);
}

void Repair(void* stream, void* q, void* weights, void* cache, void* table, void* positions, void* flags,
            void* keys, void* scratch, uint32_t rows, uint32_t pages, uint32_t pageSize, uint64_t stride,
            uint32_t columns) {
    ling_csa_repair<<<REPAIR_CORES, nullptr, stream>>>((uint8_t*)q, (uint8_t*)weights, (uint8_t*)cache,
        (uint8_t*)table, (uint8_t*)positions, (uint8_t*)flags, (uint8_t*)keys, (uint8_t*)scratch,
        rows, pages, pageSize, stride, columns);
}
}  // namespace ling_csa
