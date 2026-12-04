// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int kHot = 10240;
constexpr int kTopK = 2048;
constexpr int kTile = 128;
constexpr int kHalves = 2;
constexpr int kChunk = kTopK / kHalves;
constexpr int kTilesPerPlane = kChunk / kTile;
constexpr int kStripes = 4;
constexpr int kStripe = kHot / kStripes;
constexpr int kPlaneBatch = 8;
constexpr int kGroupWords = 8;
constexpr int kGroupFirst = 0;
constexpr int kGroupWidth = 1;
constexpr int kGroupOwner = 3;
constexpr uint16_t kPresent = 0x3c00;

template <HardEvent Event>
__aicore__ inline void Sync(TPipe &pipe)
{
    const auto id = static_cast<event_t>(pipe.FetchEventID(Event));
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

template <class T>
__aicore__ inline GlobalTensor<T> Global(GM_ADDR raw)
{
    GlobalTensor<T> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(raw));
    return out;
}
} // namespace

extern "C" __global__ __aicore__ void hisparse_mark_dynamic_query_planes(
    GM_ADDR hitSlots, GM_ADDR rowOwners, GM_ADDR planes, GM_ADDR flags, uint32_t rows, uint32_t ownerRows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> hitBuf, markBuf, tileBuf;
    pipe.InitBuffer(hitBuf, kChunk * sizeof(int16_t));
    pipe.InitBuffer(markBuf, kHot * sizeof(uint16_t));
    pipe.InitBuffer(tileBuf, kTilesPerPlane * sizeof(int32_t));
    auto hits = hitBuf.Get<int16_t>();
    auto mark = markBuf.Get<uint16_t>();
    auto tileCounts = tileBuf.Get<int32_t>();
    const int block = GetBlockIdx();
    const int owner = Global<int32_t>(rowOwners).GetValue(block / kHalves);
    const bool live = owner >= 0 && owner < ownerRows;
    if (live) {
        DataCopy(hits, Global<int16_t>(hitSlots)[block * kChunk], kChunk);
    }

    // Every FP32 prefix span has one DMA writer, including owners unused in this replay.
    if (live || block < kHalves * ownerRows) {
        Duplicate(mark, uint16_t(0), kHot);
    }
    if (block < kHalves * ownerRows) {
        Sync<HardEvent::V_MTE3>(pipe);
        for (int half = block; half < kHalves * ownerRows; half += kHalves * rows) {
            DataCopy(Global<float>(flags)[half * (kHot / kHalves)], mark.ReinterpretCast<float>(), kHot / kHalves);
        }
        if (live) {
            Sync<HardEvent::MTE3_S>(pipe);
        }
    }

    auto counts = Global<int32_t>(flags)[ownerRows * kHot + block * kTilesPerPlane];
    if (!live) {
        Duplicate(tileCounts, int32_t(0), kTilesPerPlane);
        Sync<HardEvent::V_MTE3>(pipe);
        DataCopy(counts, tileCounts, kTilesPerPlane);
        return;
    }
    Sync<HardEvent::MTE2_S>(pipe);
    Sync<HardEvent::V_S>(pipe);
    for (int tile = 0; tile < kTilesPerPlane; ++tile) {
        int refs = 0;
        for (int lane = 0; lane < kTile; ++lane) {
            const int slot = hits.GetValue(tile * kTile + lane);
            if (slot >= 0 && slot < kHot) {
                mark.SetValue(slot, kPresent);
                ++refs;
            }
        }
        tileCounts.SetValue(tile, refs);
    }
    Sync<HardEvent::S_MTE3>(pipe);
    DataCopy(Global<uint16_t>(planes)[block * kHot], mark, kHot);
    DataCopy(counts, tileCounts, kTilesPerPlane);
}

extern "C" __global__ __aicore__ void hisparse_reduce_dynamic_query_planes(
    GM_ADDR groups, GM_ADDR rowOwners, GM_ADDR planes, GM_ADDR flags, uint32_t rows, uint32_t ownerRows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const int block = GetBlockIdx();
    const int leader = block / kStripes;
    const int part = block % kStripes;
    auto group = Global<int32_t>(groups)[leader * kGroupWords];
    const int width = group.GetValue(kGroupWidth);
    if (width <= 0) return;
    const int first = group.GetValue(kGroupFirst);
    const int owner = group.GetValue(kGroupOwner);
    if (first != leader || width > rows - first || owner < 0 || owner >= ownerRows) return;
    auto owners = Global<int32_t>(rowOwners);
    for (int q = first; q < first + width; ++q) {
        if (owners.GetValue(q) != owner) return;
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> inputs, result, outputBuf;
    pipe.InitBuffer(inputs, kPlaneBatch * kStripe * sizeof(uint16_t));
    pipe.InitBuffer(result, kStripe * sizeof(uint16_t));
    pipe.InitBuffer(outputBuf, kStripe * sizeof(float));
    auto local = inputs.Get<uint16_t>();
    auto unionFlags = result.Get<uint16_t>();
    const auto scratch = Global<uint16_t>(planes);
    Duplicate(unionFlags, uint16_t(0), kStripe);
    const int steps = width * kHalves;
    for (int start = 0; start < steps; start += kPlaneBatch) {
        const int batch = steps - start < kPlaneBatch ? steps - start : kPlaneBatch;
        for (int i = 0; i < batch; ++i) {
            const int row = first * kHalves + start + i;
            DataCopy(local[i * kStripe], scratch[row * kHot + part * kStripe], kStripe);
        }
        Sync<HardEvent::MTE2_V>(pipe);
        for (int i = 0; i < batch; ++i) {
            Or(unionFlags, unionFlags, local[i * kStripe], kStripe);
            PipeBarrier<PIPE_V>();
        }
        if (start + batch < steps) {
            Sync<HardEvent::V_MTE2>(pipe);
        }
    }
    auto output = outputBuf.Get<float>();
    Cast(output, unionFlags.ReinterpretCast<half>(), RoundMode::CAST_NONE, kStripe);
    Sync<HardEvent::V_MTE3>(pipe);
    DataCopy(Global<float>(flags)[owner * kHot + part * kStripe], output, kStripe);
}

extern "C" void hisparse_launch_dynamic_hit_marks(uint32_t rows, uint32_t ownerRows, void *stream,
                                                  uint8_t *hitSlots, uint8_t *rowOwners, uint8_t *groups,
                                                  uint8_t *planes, uint8_t *flags)
{
    hisparse_mark_dynamic_query_planes<<<rows * kHalves, nullptr, stream>>>(hitSlots, rowOwners, planes, flags,
                                                                            rows, ownerRows);
    hisparse_reduce_dynamic_query_planes<<<rows * kStripes, nullptr, stream>>>(groups, rowOwners, planes, flags,
                                                                               rows, ownerRows);
}
