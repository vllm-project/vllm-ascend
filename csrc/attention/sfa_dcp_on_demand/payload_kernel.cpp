// SPDX-License-Identifier: Apache-2.0
// Each rank contributes two adjacent planes [R * 512 main | R * 64 rope].
// The transport shape [R, 1, 576] does not interleave fields within a row.
#include "kernel_utils.h"

using namespace AscendC;
using namespace sfa_dcp;

namespace {
using Word = uint16_t;  // Preserve all FP16 and BF16 bit patterns.
constexpr uint32_t kBatch = 64;
constexpr uint32_t kRopeStart = kBatch * kMain;
constexpr uint32_t kIndexTile = 1024;

class SfaDcpPayload {
public:
    __aicore__ inline void Init(TPipe& pipe, __gm__ void* main, __gm__ void* rope, __gm__ void* wire,
                               uint64_t rows, uint32_t capacity, uint32_t indexBytes)
    {
        main_.SetGlobalBuffer((__gm__ Word*)main);
        rope_.SetGlobalBuffer((__gm__ Word*)rope);
        wire_.SetGlobalBuffer((__gm__ Word*)wire);
        rows_ = rows;
        capacity_ = capacity;
        pipe.InitBuffer(indices_, kIndexTile * indexBytes);
        pipe.InitBuffer(ping_, kBatch * kWidth * sizeof(Word));
        pipe.InitBuffer(pong_, kBatch * kWidth * sizeof(Word));
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    __aicore__ inline void Pack(__gm__ void* local, uint64_t mainPitch, uint64_t ropePitch, uint32_t pageShift,
                               uint32_t liveRows, uint32_t tile)
    {
        mainPitch_ = mainPitch;
        ropePitch_ = ropePitch;
        pageShift_ = pageShift;
        pageMask_ = (1U << pageShift) - 1;
        GlobalTensor<int64_t> slots;
        slots.SetGlobalBuffer((__gm__ int64_t*)local);
        auto ids = indices_.Get<int64_t>();
        for (uint32_t start = GetBlockIdx() * tile; start < capacity_; start += GetBlockNum() * tile) {
            const uint32_t count = capacity_ - start < tile ? capacity_ - start : tile;
            const uint32_t remaining = start < liveRows ? liveRows - start : 0;
            const uint32_t live = remaining < count ? remaining : count;
            if (live) {
                LoadIndices(ids, slots[start], live);
            }
            for (uint32_t i = 0; i < count; i += kBatch) {
                const uint32_t size = count - i < kBatch ? count - i : kBatch;
                const uint32_t left = i < live ? live - i : 0;
                const uint32_t n = left < size ? left : size;
                auto payload = NextBuffer();
                if (n) {
                    Move<true>(payload, ids[i], n, ids.GetValue(i + n - 1));
                }
                if (n < size) {
                    Zero(payload, n, size - n);
                }
                SyncPipe<HardEvent::MTE2_MTE3>(event_);
                const uint64_t row = start + i;
                DataCopy(wire_[row * kMain], payload, size * kMain);
                DataCopy(wire_[static_cast<uint64_t>(capacity_) * kMain + row * kRope],
                         payload[kRopeStart], size * kRope);
                SetFlag<HardEvent::MTE3_MTE2>(event_);
            }
        }
        Drain();
    }

    __aicore__ inline void Scatter(__gm__ void* dest, uint32_t tasks)
    {
        GlobalTensor<int32_t> slots;
        slots.SetGlobalBuffer((__gm__ int32_t*)dest);
        auto ids = indices_.Get<int32_t>();
        const uint32_t tiles = (capacity_ + kIndexTile - 1) / kIndexTile;
        for (uint32_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const uint64_t base = static_cast<uint64_t>(task / tiles) * capacity_;
            const uint32_t start = (task % tiles) * kIndexTile;
            const uint32_t count = capacity_ - start < kIndexTile ? capacity_ - start : kIndexTile;
            LoadIndices(ids, slots[base + start], count);
            const uint64_t mainStart = base * kWidth + static_cast<uint64_t>(start) * kMain;
            const uint64_t ropeStart = base * kWidth + static_cast<uint64_t>(capacity_) * kMain +
                                       static_cast<uint64_t>(start) * kRope;
            for (uint32_t i = 0; i < count; i += kBatch) {
                // A verified invalid suffix needs neither DMA nor a pipeline turn.
                uint32_t n = count - i < kBatch ? count - i : kBatch;
                uint64_t last = 0;
                while (n) {
                    last = static_cast<uint64_t>(ids.GetValue(i + n - 1));
                    if (last < rows_) {
                        break;
                    }
                    --n;
                }
                if (!n) {
                    continue;
                }
                auto payload = NextBuffer();
                DataCopy(payload, wire_[mainStart + static_cast<uint64_t>(i) * kMain], n * kMain);
                DataCopy(payload[kRopeStart], wire_[ropeStart + static_cast<uint64_t>(i) * kRope], n * kRope);
                SyncPipe<HardEvent::MTE2_MTE3>(event_);
                Move<false>(payload, ids[i], n, last);
                SetFlag<HardEvent::MTE3_MTE2>(event_);
            }
        }
        Drain();
    }

private:
    template <typename Index>
    __aicore__ inline void LoadIndices(LocalTensor<Index> ids, GlobalTensor<Index> slots, uint32_t n)
    {
        // The scalar pipeline must finish reading the preceding index tile first.
        SyncPipe<HardEvent::S_MTE2>();
        Load(ids, slots, n);
        SyncPipe<HardEvent::MTE2_S>();
    }

    __aicore__ inline LocalTensor<Word> NextBuffer()
    {
        event_ = pongNext_ ? EVENT_ID1 : EVENT_ID0;
        auto payload = pongNext_ ? pong_.Get<Word>() : ping_.Get<Word>();
        pongNext_ = !pongNext_;
        WaitFlag<HardEvent::MTE3_MTE2>(event_);
        return payload;
    }

    __aicore__ inline void Drain()
    {
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }

    __aicore__ inline void Zero(LocalTensor<Word> payload, uint32_t start, uint32_t n)
    {
        // Order vector fills with both the previous store and current reads.
        SyncPipe<HardEvent::MTE2_V>(event_);
        Duplicate(payload[start * kMain], static_cast<Word>(0), n * kMain);
        Duplicate(payload[kRopeStart + start * kRope], static_cast<Word>(0), n * kRope);
        SyncPipe<HardEvent::V_MTE2>(event_);
    }

    template <bool Packing>
    __aicore__ inline void CopyRun(LocalTensor<Word> payload, uint32_t start, uint64_t slot, uint32_t n)
    {
        if constexpr (Packing) {
            if (slot >= rows_) {
                Zero(payload, start, n);
                return;
            }
            const uint64_t page = slot >> pageShift_;
            const uint64_t offset = slot & pageMask_;
            DataCopy(payload[start * kMain], main_[page * mainPitch_ + offset * kMain], n * kMain);
            DataCopy(payload[kRopeStart + start * kRope], rope_[page * ropePitch_ + offset * kRope], n * kRope);
        } else if (slot < rows_) {
            DataCopy(main_[slot * kMain], payload[start * kMain], n * kMain);
            DataCopy(rope_[slot * kRope], payload[kRopeStart + start * kRope], n * kRope);
        }
    }

    template <bool Packing, typename Index>
    __aicore__ inline void Move(LocalTensor<Word> payload, LocalTensor<Index> slots, uint32_t n, uint64_t last)
    {
        // A combined layer allocation can have gaps after every physical page.
        const uint64_t first = static_cast<uint64_t>(slots.GetValue(0));
        if (first < rows_ && n <= rows_ - first && last == first + n - 1 &&
            (!Packing || (first & pageMask_) + n <= pageMask_ + 1)) {
            bool dense = true;
            for (uint32_t j = 1; j + 1 < n; ++j) {
                if (static_cast<uint64_t>(slots.GetValue(j)) != first + j) {
                    dense = false;
                    break;
                }
            }
            if (dense) {
                CopyRun<Packing>(payload, 0, first, n);
                return;
            }
        }
        // Three sample pairs choose the loop. Validate all slots before merging.
        const uint32_t mid = n / 2;
        if (n > 2 && (static_cast<uint64_t>(slots.GetValue(1)) == first + 1 ||
                      static_cast<uint64_t>(slots.GetValue(n - 2)) + 1 == last ||
                      static_cast<uint64_t>(slots.GetValue(mid - 1)) + 1 ==
                          static_cast<uint64_t>(slots.GetValue(mid)))) {
            uint32_t begin = 0;
            uint64_t slot = first;
            for (uint32_t j = 1; j <= n; ++j) {
                // Flush the final run without reading past the live prefix.
                const uint64_t next = j < n ? static_cast<uint64_t>(slots.GetValue(j)) : rows_;
                if (slot < rows_ && next < rows_ && next == slot + (j - begin) &&
                    (!Packing || (next & pageMask_) != 0)) {
                    continue;
                }
                CopyRun<Packing>(payload, begin, slot, j - begin);
                begin = j;
                slot = next;
            }
            return;
        }
        for (uint32_t j = 0; j < n; ++j) {
            CopyRun<Packing>(payload, j, static_cast<uint64_t>(slots.GetValue(j)), 1);
        }
    }

    GlobalTensor<Word> main_, rope_, wire_;
    TBuf<TPosition::VECCALC> indices_, ping_, pong_;
    uint64_t mainPitch_, ropePitch_, rows_;
    uint32_t pageShift_, pageMask_, capacity_;
    event_t event_;
    bool pongNext_ = false;
};
}  // namespace

extern "C" __global__ __aicore__ void sfa_dcp_pack(__gm__ void* main, __gm__ void* rope, __gm__ void* slots,
                                                  __gm__ void* wire, uint64_t mainPitch, uint64_t ropePitch,
                                                  uint64_t rows, uint32_t pageShift, uint32_t live,
                                                  uint32_t capacity, uint32_t tile)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SfaDcpPayload op;
    op.Init(pipe, main, rope, wire, rows, capacity, sizeof(int64_t));
    op.Pack(slots, mainPitch, ropePitch, pageShift, live, tile);
}

extern "C" __global__ __aicore__ void sfa_dcp_scatter_by_owner(__gm__ void* wire, __gm__ void* slots,
                                                              __gm__ void* main, __gm__ void* rope,
                                                              uint32_t capacity, uint32_t rows, uint32_t tasks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SfaDcpPayload op;
    op.Init(pipe, main, rope, wire, rows, capacity, sizeof(int32_t));
    op.Scatter(slots, tasks);
}

extern "C" void launch_sfa_dcp_pack(void* stream, void* main, void* rope, void* slots, void* wire,
                                    uint64_t mainPitch, uint64_t ropePitch, uint64_t rows, uint32_t pageShift,
                                    uint32_t live, uint32_t capacity, uint32_t aiv)
{
    const uint32_t perCore = (capacity - 1) / aiv + 1;
    const uint32_t tile = perCore >= kIndexTile ? kIndexTile : (perCore + kBatch - 1) / kBatch * kBatch;
    const uint32_t tasks = (capacity - 1) / tile + 1;
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    sfa_dcp_pack<<<blocks, nullptr, stream>>>(main, rope, slots, wire, mainPitch, ropePitch,
                                             rows, pageShift, live, capacity, tile);
}

extern "C" void launch_sfa_dcp_scatter_by_owner(void* stream, void* wire, void* slots, void* main, void* rope,
                                                uint32_t capacity, uint32_t rows, uint32_t owners, uint32_t aiv)
{
    const uint32_t tasks = owners * ((capacity + kIndexTile - 1) / kIndexTile);
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    sfa_dcp_scatter_by_owner<<<blocks, nullptr, stream>>>(wire, slots, main, rope, capacity, rows, tasks);
}
