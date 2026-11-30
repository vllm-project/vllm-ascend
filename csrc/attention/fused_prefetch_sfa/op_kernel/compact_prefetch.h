// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#include "kernel_operator.h"

namespace hisparse_compact {
using namespace AscendC;

constexpr uint32_t kMaxRows = 1024;
constexpr uint32_t kRowBytes = 656;
constexpr uint32_t kRowPitch = (kRowBytes + 31) / 32 * 32;
constexpr uint32_t kPlanTile = 64;
constexpr uint32_t kBatchRows = 8;

template <HardEvent Event>
__aicore__ inline void Fence()
{
    const auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(Event));
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}

__aicore__ inline uint32_t Min(uint32_t left, uint32_t right)
{
    return left < right ? left : right;
}

__aicore__ inline void LoadInts(const LocalTensor<int32_t>& local, __gm__ int32_t* address, uint32_t length)
{
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(address, length);
    DataCopyPad(local, gm, DataCopyExtParams{1, length * uint32_t(sizeof(int32_t)), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
}

class CompactPipeline {
public:
    __aicore__ inline CompactPipeline() {}

    __aicore__ inline void Init(TPipe& pipe, GM_ADDR host, GM_ADDR hot, uint32_t hostRows,
                               uint32_t hotRows, uint32_t blockRows, uint64_t hotStrideBytes)
    {
        host_.SetGlobalBuffer(host, uint64_t(hostRows) * kRowBytes);
        const uint64_t lastRow = uint64_t(hotRows) - 1;
        const uint64_t hotExtent = (lastRow / blockRows) * hotStrideBytes + (lastRow % blockRows + 1) * kRowBytes;
        hot_.SetGlobalBuffer(hot, hotExtent);
        hostRows_ = hostRows;
        hotRows_ = hotRows;
        blockRows_ = blockRows;
        blockPadding_ = hotStrideBytes - uint64_t(blockRows) * kRowBytes;
        pipe.InitBuffer(counts_, kMaxRows * sizeof(int32_t));
        pipe.InitBuffer(plan_, 2 * kPlanTile * sizeof(int32_t));
        pipe.InitBuffer(destinations_, 2 * kBatchRows * sizeof(int32_t));
        pipe.InitBuffer(payload_, 2, kBatchRows * kRowPitch);
        pipe.InitBuffer(zeros_, kRowPitch);
    }

    __aicore__ inline void LoadCounts(__gm__ int32_t* address, uint32_t rows)
    {
        LoadInts(counts_.Get<int32_t>(), address, rows);
        Fence<HardEvent::MTE2_S>();
    }

    __aicore__ inline uint32_t Count(uint32_t row, uint32_t topk)
    {
        const int32_t count = counts_.Get<int32_t>().GetValue(row);
        return count > 0 ? Min(uint32_t(count), topk) : 0;
    }

    __aicore__ inline void CopyPlan(__gm__ int32_t* source, __gm__ int32_t* destination, uint32_t length)
    {
        const auto plan = plan_.Get<int32_t>();
        for (uint32_t first = 0; first < length;) {
            const uint32_t tile = Min(kPlanTile, length - first);
            // Reuse the metadata buffer after Scalar consumed the previous tile.
            Fence<HardEvent::S_MTE2>();
            LoadInts(plan, source + first, tile);
            LoadInts(plan[kPlanTile], destination + first, tile);
            Fence<HardEvent::MTE2_S>();
            for (uint32_t offset = 0; offset < tile; offset += kBatchRows) {
                Submit(plan[offset], plan[kPlanTile + offset], Min(kBatchRows, tile - offset));
            }
            first += tile;
        }
    }

    __aicore__ inline void Finish()
    {
        if (hasPending_) {
            StorePending();
        }
        Fence<HardEvent::MTE3_S>();
    }

private:
    __aicore__ inline void Submit(const LocalTensor<int32_t>& source, const LocalTensor<int32_t>& destination,
                                  uint32_t length)
    {
        auto buffer = payload_.AllocTensor<uint8_t>();
        auto slots = destinations_.Get<int32_t>()[nextSlot_ * kBatchRows];
        uint32_t size = 0;
        const DataCopyExtParams move{1, kRowBytes, 0, 0, 0};
        const DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        for (uint32_t i = 0; i < length; ++i) {
            const int32_t src = source.GetValue(i);
            const int32_t dst = destination.GetValue(i);
            if (src < 0 || dst < 0 || uint32_t(dst) >= hotRows_) {
                continue;
            }
            const bool readHost = uint32_t(src) < hostRows_;
            slots.SetValue(size, readHost ? dst : ~dst);
            if (readHost) {
                DataCopyPad(buffer[size * kRowPitch], host_[uint64_t(src) * kRowBytes], move, pad);
            }
            ++size;
        }
        // One queue event per batch, with two independent MTE2/MTE3 buffers.
        payload_.EnQue(buffer);
        if (hasPending_) {
            StorePending();
        }
        pending_ = size;
        hasPending_ = true;
        nextSlot_ ^= 1U;
    }

    __aicore__ inline void StorePending()
    {
        auto buffer = payload_.DeQue<uint8_t>();
        const auto slots = destinations_.Get<int32_t>()[(nextSlot_ ^ 1U) * kBatchRows];
        const DataCopyExtParams move{1, kRowBytes, 0, 0, 0};
        for (uint32_t i = 0; i < pending_; ++i) {
            const int32_t slot = slots.GetValue(i);
            const uint32_t dst = slot >= 0 ? uint32_t(slot) : uint32_t(~slot);
            uint64_t output = uint64_t(dst) * kRowBytes;
            if (blockPadding_ != 0) {
                output += uint64_t(dst / blockRows_) * blockPadding_;
            }
            if (slot >= 0) {
                // DataCopyPad writes exactly 656 bytes, including for unaligned GM rows.
                DataCopyPad(hot_[output], buffer[i * kRowPitch], move);
            } else {
                // Match the compact Triton path for positive out-of-range Host rows.
                if (!zerosReady_) {
                    Duplicate(zeros_.Get<int32_t>(), int32_t(0), kRowPitch / sizeof(int32_t));
                    Fence<HardEvent::V_MTE3>();
                    zerosReady_ = true;
                }
                DataCopyPad(hot_[output], zeros_.Get<uint8_t>(), move);
            }
        }
        payload_.FreeTensor(buffer);
    }

    GlobalTensor<uint8_t> host_;
    GlobalTensor<uint8_t> hot_;
    TBuf<TPosition::VECIN> counts_;
    TBuf<TPosition::VECIN> plan_;
    TBuf<TPosition::VECCALC> destinations_;
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 2> payload_;
    TBuf<TPosition::VECOUT> zeros_;
    uint32_t hostRows_;
    uint32_t hotRows_;
    uint32_t blockRows_;
    uint64_t blockPadding_;
    uint32_t nextSlot_ = 0;
    uint32_t pending_ = 0;
    bool hasPending_ = false;
    bool zerosReady_ = false;
};

__aicore__ inline void RunPrefetch(TPipe &pipe, GM_ADDR host, GM_ADDR hot, GM_ADDR srcPlan,
    GM_ADDR dstPlan, GM_ADDR counts, uint32_t rows, uint32_t topk, uint32_t hostRows,
    uint32_t hotRows, uint32_t blockRows, uint64_t hotStrideBytes, uint32_t core, uint32_t cores)
{
    CompactPipeline pipeline;
    pipeline.Init(pipe, host, hot, hostRows, hotRows, blockRows, hotStrideBytes);
    pipeline.LoadCounts(reinterpret_cast<__gm__ int32_t*>(counts), rows);

    // Compact MTP plans can pack misses into only the first query rows.
    // Partition the actual miss prefix instead of statically assigning a row per AIV.
    uint64_t total = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        total += pipeline.Count(row, topk);
    }
    if (total == 0) {
        return;
    }
    const uint64_t perCore = total / cores;
    const uint32_t extra = uint32_t(total % cores);
    uint64_t skip = perCore * core + Min(core, extra);
    uint64_t remaining = perCore + (core < extra ? 1 : 0);
    if (remaining == 0) {
        return;
    }

    auto* source = reinterpret_cast<__gm__ int32_t*>(srcPlan);
    auto* destination = reinterpret_cast<__gm__ int32_t*>(dstPlan);
    for (uint32_t row = 0; row < rows && remaining > 0; ++row) {
        const uint32_t count = pipeline.Count(row, topk);
        if (skip >= count) {
            skip -= count;
            continue;
        }
        const uint32_t available = count - uint32_t(skip);
        const uint32_t length = remaining < available ? uint32_t(remaining) : available;
        const uint64_t first = uint64_t(row) * topk + skip;
        pipeline.CopyPlan(source + first, destination + first, length);
        remaining -= length;
        skip = 0;
    }
    pipeline.Finish();
}
} // namespace hisparse_compact
