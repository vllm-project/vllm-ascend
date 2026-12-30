// SPDX-License-Identifier: Apache-2.0
#include "kernel_utils.h"

using namespace AscendC;
using namespace sfa_dcp;

// All AIVs count independently. Even the last short tile contains whole pages.
extern "C" __global__ __aicore__ void sfa_dcp_count_tiles_by_owner(__gm__ void* mask, __gm__ void* tileCounts,
                                                                  uint32_t rows, uint32_t tiles, uint32_t tasks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<int32_t> hits, counts;
    hits.SetGlobalBuffer((__gm__ int32_t*)mask);
    counts.SetGlobalBuffer((__gm__ int32_t*)tileCounts);
    TBuf<TPosition::VECCALC> input, values, partial, output;
    pipe.InitBuffer(input, kTile * sizeof(int32_t));
    pipe.InitBuffer(values, kTile * sizeof(float));
    pipe.InitBuffer(partial, (kTile / 64) * sizeof(float));
    pipe.InitBuffer(output, 32);
    auto raw = input.Get<int32_t>();
    auto flt = values.Get<float>();
    auto tmp = partial.Get<float>();
    auto out = output.Get<int32_t>();

    for (uint32_t t = GetBlockIdx(); t < tasks; t += GetBlockNum()) {
        const uint32_t owner = t / tiles;
        const uint32_t row = (t % tiles) * kTile;
        const uint32_t count = rows - row < kTile ? rows - row : kTile;
        SyncPipe<HardEvent::V_MTE2>();
        DataCopy(raw, hits[owner * rows + row], count);
        SyncPipe<HardEvent::MTE2_V>();
        // Count each positive mask entry once, even for repeated local hits.
        Mins(raw, raw, static_cast<int32_t>(1), count);
        PipeBarrier<PIPE_V>();
        Maxs(raw, raw, static_cast<int32_t>(0), count);
        PipeBarrier<PIPE_V>();
        Cast(flt, raw, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        const uint32_t repeats = count / 64;
        WholeReduceSum<float>(tmp, flt, 64, repeats, 1, 1, 8);
        SyncPipe<HardEvent::V_S>();
        float sum = 0.0F;
        for (uint32_t i = 0; i < repeats; ++i) {
            sum += tmp.GetValue(i);
        }
        SyncPipe<HardEvent::MTE3_S>();
        out.SetValue(0, static_cast<int32_t>(sum));
        SyncPipe<HardEvent::S_MTE3>();
        Store(counts[t], out, 1);
    }
    SyncPipe<HardEvent::MTE3_S>();
}

// One AIV per owner scans tile counts in place. Each inclusive prefix sum
// is the exclusive end of that tile's compacted output interval.
extern "C" __global__ __aicore__ void sfa_dcp_scan_tile_counts(__gm__ void* tileEnds, __gm__ void* ownerTotals,
                                                              uint32_t tiles)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    GlobalTensor<int32_t> counts, sums;
    counts.SetGlobalBuffer((__gm__ int32_t*)tileEnds);
    sums.SetGlobalBuffer((__gm__ int32_t*)ownerTotals);
    TBuf<TPosition::VECCALC> buffer, output;
    pipe.InitBuffer(buffer, kTile * sizeof(int32_t));
    pipe.InitBuffer(output, 32);
    auto buf = buffer.Get<int32_t>();
    auto out = output.Get<int32_t>();
    auto* ptr = reinterpret_cast<__ubuf__ int32_t*>(buf.GetPhyAddr());
    const uint32_t owner = GetBlockIdx();
    int32_t acc = 0;
    for (uint32_t pos = 0; pos < tiles; pos += kTile) {
        const uint32_t n = tiles - pos < kTile ? tiles - pos : kTile;
        if (pos > 0) {
            SyncPipe<HardEvent::MTE3_MTE2>();
        }
        Load(buf, counts[owner * tiles + pos], n);
        SyncPipe<HardEvent::MTE2_S>();
        for (uint32_t i = 0; i < n; ++i) {
            acc += ptr[i];
            ptr[i] = acc;
        }
        SyncPipe<HardEvent::S_MTE3>();
        Store(counts[owner * tiles + pos], buf, n);
    }
    SyncPipe<HardEvent::MTE3_S>();
    out.SetValue(0, acc);
    SyncPipe<HardEvent::S_MTE3>();
    // Even the whole owner totals tensor can be shorter than one 32-byte DMA block.
    Store(sums[owner], out, 1);
}

extern "C" void launch_sfa_dcp_count_and_scan_by_owner(void* stream, void* mask, void* tileEnds, void* ownerTotals,
                                                       uint32_t rows, uint32_t tiles, uint32_t owners, uint32_t aiv)
{
    const uint32_t tasks = owners * tiles;
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    sfa_dcp_count_tiles_by_owner<<<blocks, nullptr, stream>>>(mask, tileEnds, rows, tiles, tasks);
    sfa_dcp_scan_tile_counts<<<owners, nullptr, stream>>>(tileEnds, ownerTotals, tiles);
}

// Stable compaction over 16 pages. Inclusive tile counts delimit disjoint
// output intervals, even when a tile ends in the middle of a DMA block.
namespace {
constexpr uint32_t kWords = kTile * 2;  // Two little-endian B32 words per physical slot.

class SfaDcpSlots {
public:
    __aicore__ inline void Init(TPipe& pipe, __gm__ void* mask, __gm__ void* tileEnds,
                               __gm__ void* pages, __gm__ void* local, __gm__ void* dest,
                               uint32_t rows, uint32_t rank, uint32_t capacity)
    {
        mask_.SetGlobalBuffer((__gm__ int32_t*)mask);
        tileEnds_.SetGlobalBuffer((__gm__ int32_t*)tileEnds);
        pages32_.SetGlobalBuffer((__gm__ int32_t*)pages);
        pages64_.SetGlobalBuffer((__gm__ int64_t*)pages);
        local_.SetGlobalBuffer((__gm__ int64_t*)local);
        dest_.SetGlobalBuffer((__gm__ int32_t*)dest);
        rows_ = rows;
        rank_ = rank;
        capacity_ = capacity;
        pipe.InitBuffer(hits_, kTile * 4);
        pipe.InitBuffer(floats_, kTile * 4);
        pipe.InitBuffer(bits_, kTile / 8);
        pipe.InitBuffer(lanes_, kTile * 4);
        pipe.InitBuffer(positions_, kTile * 4);
        pipe.InitBuffer(packed_, kTile * 4);
        pipe.InitBuffer(physical_, kTile * 8);
        pipe.InitBuffer(ids_, (kTile / kPage) * 8);
        pipe.InitBuffer(bases_, (kTile / kPage) * 8);
        pipe.InitBuffer(pairs_, kWords * 4);
        pipe.InitBuffer(wordOffsets_, kWords * 4);
        pipe.InitBuffer(pageMask_, kWords * 4);
        pipe.InitBuffer(rowMask_, kWords * 4);
        pipe.InitBuffer(doubled_, kWords * 4);
        pipe.InitBuffer(lookup_, kWords * 4);
        CreateVecIndex(lanes_.Get<int32_t>(), static_cast<int32_t>(0), kTile);
        PipeBarrier<PIPE_V>();
    }

    template <bool Wide>
    __aicore__ inline void Run(uint32_t tasks)
    {
        const uint32_t tiles = (rows_ + kTile - 1) / kTile;
        // Contiguous runs of tiles distribute each owner's work across
        // the AIVs even when the core count is divisible by the DCP size.
        for (uint32_t t = GetBlockIdx(); t < tasks; t += GetBlockNum()) {
            const uint32_t owner = t / tiles;
            const uint32_t row = (t % tiles) * kTile;
            const uint32_t count = rows_ - row < kTile ? rows_ - row : kTile;
            const uint32_t offset = owner * rows_ + row;
            const uint32_t begin = row == 0 ? 0 : tileEnds_.GetValue(t - 1);
            const uint32_t end = tileEnds_.GetValue(t);
            // The final tile owns the suffix even if the whole owner is
            // empty. This range never intersects any live tile's writes.
            if (row + count == rows_ && end < capacity_) {
                Pad(owner, end);
            }
            if (begin >= capacity_ || end <= begin || end > rows_ || end - begin > count) {
                continue;
            }
            const uint32_t live = (end < capacity_ ? end : capacity_) - begin;
            if (owner == rank_) {
                SyncPipe<HardEvent::S_MTE2>();
                const uint32_t n = count / kPage;
                if constexpr (Wide) {
                    Load(ids_.Get<int64_t>(), pages64_[row / kPage], n);
                } else {
                    Load(ids_.Get<int32_t>(), pages32_[row / kPage], n);
                }
            }
            const bool full = end - begin == count;
            if (!full) {
                SyncPipe<HardEvent::V_MTE2>();
                DataCopy(hits_.Get<int32_t>(), mask_[offset], count);
            }
            SyncPipe<HardEvent::MTE3_V>();
            LocalTensor<int32_t> selected = lanes_.Get<int32_t>();
            if (!full) {
                SyncPipe<HardEvent::MTE2_V>();
                Compact(count);
                selected = packed_.Get<int32_t>();
            }
            LocalTensor<int32_t> positions = positions_.Get<int32_t>();
            Adds(positions, selected, static_cast<int32_t>(offset), live);
            SyncPipe<HardEvent::V_MTE3>();
            Store(dest_[owner * capacity_ + begin], positions, live);
            if (owner == rank_) {
                MapLocal<Wide>(selected, count / kPage, live);
                SyncPipe<HardEvent::V_MTE3>();
                Store(local_[begin], physical_.Get<int64_t>(), live);
            }
        }
    }

private:
    __aicore__ inline void Pad(uint32_t owner, uint32_t first)
    {
        // Both words of an INT64 -1 are INT32 -1. Reuse one UB vector
        // for the remote destinations and, on this rank, the send slots.
        const uint32_t tail = capacity_ - first;
        const uint32_t chunk = tail < kTile ? tail : kTile;
        SyncPipe<HardEvent::MTE3_V>();
        Duplicate(physical_.Get<int32_t>(), static_cast<int32_t>(-1), owner == rank_ ? 2 * chunk : chunk);
        SyncPipe<HardEvent::V_MTE3>();
        for (uint32_t pos = first; pos < capacity_; pos += chunk) {
            const uint32_t n = capacity_ - pos < chunk ? capacity_ - pos : chunk;
            Store(dest_[owner * capacity_ + pos], physical_.Get<int32_t>(), n);
            if (owner == rank_) {
                Store(local_[pos], physical_.Get<int64_t>(), n);
            }
        }
    }

    __aicore__ inline void Compact(uint32_t count)
    {
        // Only membership is converted. Addresses, including offsets
        // beyond 2^24, remain integer throughout.
        Cast(floats_.Get<float>(), hits_.Get<int32_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        CompareScalar(bits_.Get<uint8_t>(), floats_.Get<float>(), 0.0F, CMPMODE::GT, count);
        PipeBarrier<PIPE_V>();
        CompactMask(packed_.Get<uint32_t>(), lanes_.Get<uint32_t>(), bits_.Get<uint32_t>(), count);
    }

    __aicore__ inline void InitPairs()
    {
        // Byte offsets [0,0,4,4,...] duplicate each compacted row into
        // the two words of the corresponding INT64 result.
        CreateVecIndex(pairs_.Get<int32_t>(), static_cast<int32_t>(0), kWords);
        Duplicate(pageMask_.Get<int32_t>(), static_cast<int32_t>(kTile - kPage), kWords);
        Duplicate(wordOffsets_.Get<int32_t>(), static_cast<int32_t>(0), kWords);
        Duplicate(rowMask_.Get<int32_t>(), static_cast<int32_t>(kPage - 1), kWords);
        PipeBarrier<PIPE_V>();
        ShiftRight(pairs_.Get<uint32_t>(), pairs_.Get<uint32_t>(), uint32_t(1), kWords);
        uint64_t high[2] = {0xaaaaaaaaaaaaaaaaULL, 0};
        Duplicate(wordOffsets_.Get<int32_t>(), static_cast<int32_t>(4), high, kWords / 64, 1, 8);
        Duplicate(rowMask_.Get<int32_t>(), static_cast<int32_t>(0), high, kWords / 64, 1, 8);
        PipeBarrier<PIPE_V>();
        ShiftLeft(pairs_.Get<uint32_t>(), pairs_.Get<uint32_t>(), uint32_t(2), kWords);
        PipeBarrier<PIPE_V>();
    }

    template <bool Wide>
    __aicore__ inline void MapLocal(LocalTensor<int32_t> selected, uint32_t pages, uint32_t live)
    {
        if (!pairsReady_) {
            InitPairs();
            pairsReady_ = true;
        }
        // Scalar work scales with pages (at most 16), including for dense
        // tiles. Shift unsigned to preserve wraparound for arbitrary IDs.
        SyncPipe<HardEvent::MTE2_S>();
        SyncPipe<HardEvent::V_S>();
        const auto* p32 = reinterpret_cast<const __ubuf__ int32_t*>(ids_.Get<int32_t>().GetPhyAddr());
        const auto* p64 = reinterpret_cast<const __ubuf__ int64_t*>(ids_.Get<int64_t>().GetPhyAddr());
        auto* bases = reinterpret_cast<__ubuf__ uint64_t*>(bases_.Get<int64_t>().GetPhyAddr());
        for (uint32_t i = 0; i < pages; ++i) {
            const uint64_t page = Wide ? p64[i] : p32[i];
            bases[i] = page * kPage;
        }
        SyncPipe<HardEvent::S_V>();
        const uint32_t words = 2 * live;
        Gather(doubled_.Get<int32_t>(), selected, pairs_.Get<uint32_t>(), 0, words);
        PipeBarrier<PIPE_V>();
        // Bits [10:7] select one of 16 pages. Divide by 16 to convert
        // its row offset to an 8-byte table offset, then select low/high.
        And(lookup_.Get<uint16_t>(), doubled_.Get<uint16_t>(), pageMask_.Get<uint16_t>(), 2 * words);
        PipeBarrier<PIPE_V>();
        And(doubled_.Get<uint16_t>(), doubled_.Get<uint16_t>(), rowMask_.Get<uint16_t>(), 2 * words);
        ShiftRight(lookup_.Get<uint32_t>(), lookup_.Get<uint32_t>(), uint32_t(4), words);
        PipeBarrier<PIPE_V>();
        Add(lookup_.Get<int32_t>(), lookup_.Get<int32_t>(), wordOffsets_.Get<int32_t>(), words);
        PipeBarrier<PIPE_V>();
        Gather(physical_.Get<int32_t>(), bases_.Get<int32_t>(), lookup_.Get<uint32_t>(), 0, words);
        PipeBarrier<PIPE_V>();
        // Page bases have seven zero low bits. Adding [row % 128, 0]
        // cannot carry into the high word, even for negative page IDs.
        Add(physical_.Get<int32_t>(), physical_.Get<int32_t>(), doubled_.Get<int32_t>(), words);
    }

    GlobalTensor<int32_t> mask_, tileEnds_, pages32_, dest_;
    GlobalTensor<int64_t> pages64_, local_;
    TBuf<TPosition::VECCALC> hits_, floats_, bits_, lanes_, positions_, packed_, physical_, ids_, bases_;
    TBuf<TPosition::VECCALC> pairs_, wordOffsets_, pageMask_, rowMask_, doubled_, lookup_;
    uint32_t rows_, rank_, capacity_;
    bool pairsReady_ = false;
};
}  // namespace

extern "C" __global__ __aicore__ void sfa_dcp_slots_by_owner(__gm__ void* mask, __gm__ void* tileEnds,
                                                            __gm__ void* pages, __gm__ void* local, __gm__ void* dest,
                                                            uint32_t rows, uint32_t rank, uint32_t capacity,
                                                            uint32_t wide, uint32_t tasks)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    SfaDcpSlots op;
    op.Init(pipe, mask, tileEnds, pages, local, dest, rows, rank, capacity);
    if (wide) {
        op.Run<true>(tasks);
    } else {
        op.Run<false>(tasks);
    }
}

extern "C" void launch_sfa_dcp_slots_by_owner(void* stream, void* mask, void* tileEnds, void* pages, void* local,
                                              void* dest, uint32_t rows, uint32_t rank, uint32_t capacity,
                                              uint32_t wide, uint32_t owners, uint32_t aiv)
{
    const uint32_t tasks = owners * ((rows + kTile - 1) / kTile);
    const uint32_t blocks = tasks < aiv ? tasks : aiv;
    sfa_dcp_slots_by_owner<<<blocks, nullptr, stream>>>(mask, tileEnds, pages, local, dest, rows, rank, capacity,
                                                       wide, tasks);
}
