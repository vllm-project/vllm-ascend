// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace OProj {
constexpr uint32_t kMaxM = 8;
constexpr uint32_t kMaxK = 1024;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kMaxTiles = 24;
constexpr uint32_t kLanes = 2;
constexpr uint32_t kColumns = kTileN / kLanes;
constexpr uint32_t kCacheLine = 64;
constexpr uint32_t kMaxWorld = 16;

// The header maps TP rank IDs to the local addresses of peer workspaces.
// Each tile has a private INT8 activation, INT32 dot products and two epochs.
// Each (round, AIV) then has its own inbox, ready flag and acknowledgement.
constexpr uint32_t kHeaderBytes = 512;
static_assert(kMaxWorld * sizeof(uint64_t) <= kHeaderBytes);
constexpr uint32_t kAccumOffset = kMaxM * kMaxK;
constexpr uint32_t kEpochOffset = kAccumOffset + kMaxM * kTileN * sizeof(int32_t);
constexpr uint32_t kScratchBytes = kEpochOffset + 512;
constexpr uint32_t kReadyOffset = kMaxM * kColumns * sizeof(uint16_t);
constexpr uint32_t kAckOffset = kReadyOffset + kCacheLine;
constexpr uint32_t kSlotBytes = kAckOffset + kCacheLine;
static_assert(kSlotBytes % kCacheLine == 0);

constexpr bool IsValidTpGroup(int64_t rank, int64_t world)
{
    return world >= 2 && world <= kMaxWorld && (world & (world - 1)) == 0 && rank >= 0 && rank < world;
}

constexpr uint32_t Rounds(uint32_t world)
{
    uint32_t rounds = 0;
    while (world > 1) {
        world >>= 1;
        ++rounds;
    }
    return rounds;
}

constexpr uint32_t TileBytes(uint32_t world)
{
    return kScratchBytes + Rounds(world) * kLanes * kSlotBytes;
}
} // namespace OProj

constexpr uint32_t o_proj_workspace_size(uint32_t world)
{
    return OProj::kHeaderBytes + OProj::kMaxTiles * OProj::TileBytes(world);
}

extern "C" void launch_o_proj_allreduce(void *stream, void *x, void *weight, void *scale, void *offset,
                                      void *deq_scale, void *quant_bias, void *out, void *workspace,
                                      uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t world,
                                      bool dynamic, bool prepared);

#ifdef O_PROJ_ALLREDUCE_DEVICE
#include "kernel_operator.h"

namespace OProj {
using namespace AscendC;

constexpr uint32_t kCubeM = 16;
constexpr uint32_t kCubeK = 256; // 256 x 256 INT8 fills L0B.
constexpr uint32_t kFractalK = 32;
constexpr uint16_t kActivationReady = 0;
constexpr uint16_t kDotReady = 1;

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

template <typename T>
__aicore__ inline GlobalTensor<T> Global(__gm__ void *ptr)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(ptr));
    return tensor;
}

template <typename T>
__aicore__ inline T ReadScalar(__gm__ void *ptr)
{
    auto src = Global<T>(ptr);
    // Prepared scales may be rewritten in place between graph replays.
    DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(src);
    return src.GetValue(0);
}

template <bool Prepared>
__aicore__ inline void Project(TPipe &pipe, __gm__ void *x, __gm__ void *weight, GM_ADDR tile, uint32_t m,
                               uint32_t k)
{
    TBuf<TPosition::A1> input;
    TBuf<TPosition::B1> packed;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    pipe.InitBuffer(input, kCubeM * kMaxK);
    pipe.InitBuffer(packed, kTileN * kMaxK);
    pipe.InitBuffer(a, kCubeM * kCubeK);
    pipe.InitBuffer(b, kTileN * kCubeK);
    pipe.InitBuffer(c, kCubeM * kTileN * sizeof(int32_t));
    auto a1 = input.Get<int8_t>();
    auto b1 = packed.Get<int8_t>();
    auto a2 = a.Get<int8_t>();
    auto b2 = b.Get<int8_t>();
    auto c1 = c.Get<int32_t>();

    // [K / 32, 256, 32] is already in the order consumed by LoadData for B.
    DataCopy(b1, Global<int8_t>(weight)[GetBlockIdx() * k * kTileN], k * kTileN);
    if constexpr (!Prepared) {
        CrossCoreWaitFlag(kActivationReady);
        x = tile;
    }
    // All active rows fit in one 16-row fractal. Fixpipe stores only those rows.
    Nd2NzParams ndToNz{};
    ndToNz.ndNum = 1;
    ndToNz.nValue = m;
    ndToNz.dValue = k;
    ndToNz.srcDValue = k;
    ndToNz.dstNzC0Stride = kCubeM;
    ndToNz.dstNzNStride = 1;
    DataCopy(a1, Global<int8_t>(x), ndToNz);
    Fence<HardEvent::MTE2_MTE1>();

    for (uint32_t start = 0; start < k; start += kCubeK) {
        if (start != 0) {
            Fence<HardEvent::M_MTE1>();
            PipeBarrier<PIPE_ALL>();
        }
        uint32_t width = k - start < kCubeK ? k - start : kCubeK;
        LoadData2DParams load{};
        load.srcStride = 1;
        load.ifTranspose = false;
        load.repeatTimes = width / kFractalK;
        LoadData(a2, a1[start * kCubeM], load);
        load.repeatTimes = width / kFractalK * (kTileN / kCubeM);
        LoadData(b2, b1[start * kTileN], load);
        Fence<HardEvent::MTE1_M>();

        MmadParams mm{};
        mm.m = kCubeM;
        mm.n = kTileN;
        mm.k = width;
        mm.cmatrixInitVal = start == 0;
        mm.cmatrixSource = false;
        Mmad(c1, a2, b2, mm);
    }
    Fence<HardEvent::M_FIX>();
    FixpipeParamsV220 fix{};
    fix.mSize = m;
    fix.nSize = kTileN;
    fix.srcStride = kCubeM;
    fix.dstStride = kTileN;
    fix.ndNum = 1;
    fix.quantPre = QuantMode_t::NoQuant;
    Fixpipe<int32_t, int32_t, CFG_ROW_MAJOR>(Global<int32_t>(tile + kAccumOffset), c1, fix);
    CrossCoreSetFlag<2, PIPE_FIX>(kDotReady);
}

// Each AIV needs the same per-token scale. Both reduce the complete local row
// and write disjoint, 32-byte aligned halves to the cube's private input.
template <bool Dynamic>
__aicore__ inline void Quantize(TPipe &pipe, __gm__ void *x, __gm__ void *scale, __gm__ void *offset,
                                GM_ADDR tile, uint32_t m, uint32_t k, uint32_t lane, float *tokenScales)
{
    const uint32_t count = m * k;
    TBuf<TPosition::VECIN> input;
    TBuf<TPosition::VECCALC> values, temp, reduceWork;
    TBuf<TPosition::VECOUT> quant;
    pipe.InitBuffer(input, kMaxM * kMaxK * sizeof(bfloat16_t));
    pipe.InitBuffer(values, kMaxM * kMaxK * sizeof(float));
    pipe.InitBuffer(temp, kMaxM * kMaxK * sizeof(float));
    pipe.InitBuffer(reduceWork, kMaxK * sizeof(float));
    pipe.InitBuffer(quant, kMaxM * kMaxK);
    auto row = input.Get<bfloat16_t>();
    auto fp = values.Get<float>();
    auto q = quant.Get<int8_t>();
    DataCopy(row, Global<bfloat16_t>(x), count);
    Fence<HardEvent::MTE2_V>();
    Cast(fp, row, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();

    if constexpr (Dynamic) {
        auto magnitudes = temp.Get<float>();
        Abs(magnitudes, fp, count);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < m; ++i) {
            auto absRow = magnitudes[i * k];
            ReduceMax(absRow, absRow, reduceWork.Get<float>(), k, false);
            Fence<HardEvent::V_S>();
            float peak = absRow.GetValue(0);
            tokenScales[i] = peak / 127.0f;
            Muls(fp[i * k], fp[i * k], peak == 0.0f ? 0.0f : 127.0f / peak, k);
        }
    } else {
        Muls(fp, fp, ReadScalar<float>(scale), count);
        PipeBarrier<PIPE_V>();
        Adds(fp, fp, ReadScalar<float>(offset), count);
    }
    PipeBarrier<PIPE_V>();
    Maxs(fp, fp, Dynamic ? -127.0f : -128.0f, count);
    PipeBarrier<PIPE_V>();
    Mins(fp, fp, 127.0f, count);
    PipeBarrier<PIPE_V>();
    // Round in FP32 before the A3 INT32 -> half -> INT8 conversion.
    auto rounded = temp.Get<int32_t>();
    Cast(rounded, fp, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    SetDeqScale(static_cast<half>(1.0f));
    PipeBarrier<PIPE_V>();
    auto fp16 = values.Get<half>();
    Cast(fp16, rounded, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    Cast(q, fp16, RoundMode::CAST_TRUNC, count);
    Fence<HardEvent::V_MTE3>();
    const uint32_t start = lane * (k / kLanes);
    const uint16_t halfBlocks = k / kLanes / 32;
    DataCopyParams halves{static_cast<uint16_t>(m), halfBlocks, halfBlocks, halfBlocks};
    DataCopy(Global<int8_t>(tile)[start], q[start], halves);
    CrossCoreSetFlag<2, PIPE_MTE3>(kActivationReady);
}

// Poll through MTE2 so a previously cached flag cannot satisfy the wait.
// Flags occupy distinct cache lines. Only the first word of each is used.
__aicore__ inline uint32_t ReadFlag(GM_ADDR addr, LocalTensor<uint32_t> flag)
{
    Fence<HardEvent::S_MTE2>();
    DataCopy(flag, Global<uint32_t>(addr), 8);
    Fence<HardEvent::MTE2_S>();
    return flag.GetValue(0);
}

__aicore__ inline void Publish(GM_ADDR addr, LocalTensor<uint32_t> flag, uint32_t value)
{
    flag.SetValue(0, value);
    Fence<HardEvent::S_MTE3>();
    DataCopy(Global<uint32_t>(addr), flag, 8);
    Fence<HardEvent::MTE3_S>();
}

__aicore__ inline void AllReduce(TPipe &pipe, GM_ADDR workspace, uint32_t tileOffset, uint32_t lane,
                                 uint32_t rank, uint32_t rounds, LocalTensor<bfloat16_t> result, uint32_t count)
{
    TBuf<TPosition::VECCALC> flags, sum, addend;
    TBuf<TPosition::VECIN> incoming;
    pipe.InitBuffer(flags, 32);
    pipe.InitBuffer(incoming, kMaxM * kColumns * sizeof(bfloat16_t));
    pipe.InitBuffer(sum, kMaxM * kColumns * sizeof(float));
    pipe.InitBuffer(addend, kMaxM * kColumns * sizeof(float));
    auto flag = flags.Get<uint32_t>();
    auto received = incoming.Get<bfloat16_t>();
    auto lhs = sum.Get<float>();
    auto rhs = addend.Get<float>();
    GM_ADDR epoch = workspace + tileOffset + kEpochOffset + lane * kCacheLine;
    const uint32_t previous = ReadFlag(epoch, flag);
    const uint32_t current = previous ^ 1U;
    for (uint32_t step = 0; step < rounds; ++step) {
        uint32_t peer = rank ^ (1U << step);
        uint32_t slot = tileOffset + kScratchBytes + (step * kLanes + lane) * kSlotBytes;
        GM_ADDR local = workspace + slot;
        uint64_t base = ReadScalar<uint64_t>(workspace + peer * sizeof(uint64_t));
        GM_ADDR remote = reinterpret_cast<GM_ADDR>(base) + slot;

        // A peer can begin its next launch while we are still consuming
        // this one. Two alternating phases suffice when reuse requires ACK.
        while (ReadFlag(local + kAckOffset, flag) != previous) {
        }
        Fence<HardEvent::S_MTE3>();
        Fence<HardEvent::V_MTE3>();
        DataCopy(Global<bfloat16_t>(remote), result, count);
        // Drain the payload before issuing the ready write on the same MTE
        // path. The host admits direct peer mappings only, never RDMA.
        Fence<HardEvent::MTE3_S>();
        Publish(remote + kReadyOffset, flag, current);

        while (ReadFlag(local + kReadyOffset, flag) != current) {
        }
        Fence<HardEvent::S_MTE2>();
        DataCopy(received, Global<bfloat16_t>(local), count);
        Fence<HardEvent::MTE2_S>();
        Publish(remote + kAckOffset, flag, current);

        // Both operands must be the rounded values sent in this round.
        Fence<HardEvent::MTE2_V>();
        Cast(lhs, result, RoundMode::CAST_NONE, count);
        Cast(rhs, received, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Add(lhs, lhs, rhs, count);
        PipeBarrier<PIPE_V>();
        Cast(result, lhs, RoundMode::CAST_RINT, count);
    }
    Publish(epoch, flag, current);
}

template <bool Dynamic, bool Prepared>
__aicore__ inline void Vector(TPipe &pipe, __gm__ void *x, __gm__ void *scale, __gm__ void *offset,
                              __gm__ void *deq, __gm__ void *bias, __gm__ void *out, GM_ADDR workspace,
                              uint32_t tileOffset, uint32_t m, uint32_t n, uint32_t k, uint32_t rank, uint32_t rounds)
{
    constexpr uint32_t bytes = kColumns * sizeof(int32_t);
    const uint32_t count = m * kColumns;
    uint32_t lane = GetSubBlockIdx();
    uint32_t column = GetBlockIdx() * kColumns;
    GM_ADDR tile = workspace + tileOffset;
    float tokenScales[kMaxM];
    if constexpr (!Prepared) {
        Quantize<Dynamic>(pipe, x, scale, offset, tile, m, k, lane, tokenScales);
    } else if constexpr (Dynamic) {
        for (uint32_t i = 0; i < m; ++i) {
            tokenScales[i] = ReadScalar<float>(reinterpret_cast<__gm__ float *>(scale) + i);
        }
    }

    TBuf<TPosition::VECIN> accum, correction, scales;
    TBuf<TPosition::VECCALC> values;
    TBuf<TPosition::VECOUT> output;
    pipe.InitBuffer(accum, kMaxM * bytes);
    pipe.InitBuffer(correction, bytes);
    pipe.InitBuffer(scales, bytes);
    pipe.InitBuffer(values, kMaxM * bytes);
    pipe.InitBuffer(output, kMaxM * kColumns * sizeof(bfloat16_t));
    auto dots = accum.Get<int32_t>();
    auto qbias = correction.Get<int32_t>();
    auto weights = scales.Get<float>();
    auto fp = values.Get<float>();
    auto result = output.Get<bfloat16_t>();
    DataCopy(weights, Global<float>(deq)[column], kColumns);
    if constexpr (!Dynamic) {
        if (rank == 0) {
            DataCopy(qbias, Global<int32_t>(bias)[column], kColumns);
        }
    }
    CrossCoreWaitFlag(kDotReady);
    // Gather each lane's 128 columns into a dense [m, kColumns] payload.
    DataCopyParams gather{static_cast<uint16_t>(m), bytes / 32, bytes / 32, 0};
    DataCopy(dots, Global<int32_t>(tile + kAccumOffset)[lane * kColumns], gather);
    Fence<HardEvent::MTE2_V>();
    if constexpr (!Dynamic) {
        if (rank == 0) {
            for (uint32_t i = 0; i < m; ++i) {
                Add(dots[i * kColumns], dots[i * kColumns], qbias, kColumns);
            }
            PipeBarrier<PIPE_V>();
        }
    }
    Cast(fp, dots, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    for (uint32_t i = 0; i < m; ++i) {
        auto row = fp[i * kColumns];
        Mul(row, row, weights, kColumns);
    }
    PipeBarrier<PIPE_V>();
    if constexpr (Dynamic) {
        for (uint32_t i = 0; i < m; ++i) {
            auto row = fp[i * kColumns];
            Muls(row, row, tokenScales[i], kColumns);
        }
        PipeBarrier<PIPE_V>();
    }
    Cast(result, fp, RoundMode::CAST_RINT, count);
    AllReduce(pipe, workspace, tileOffset, lane, rank, rounds, result, count);
    Fence<HardEvent::V_MTE3>();
    constexpr uint16_t rowBlocks = kColumns * sizeof(bfloat16_t) / 32;
    const uint16_t gap = (n - kColumns) * sizeof(bfloat16_t) / 32;
    DataCopyParams scatter{static_cast<uint16_t>(m), rowBlocks, 0, gap};
    DataCopy(Global<bfloat16_t>(out)[column], result, scatter);
}
} // namespace OProj
#endif // O_PROJ_ALLREDUCE_DEVICE
