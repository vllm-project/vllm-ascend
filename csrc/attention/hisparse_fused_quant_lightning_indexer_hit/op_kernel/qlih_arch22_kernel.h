// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "qlih_arch22_plan.h"

namespace qlih22 {
using namespace AscendC;
using LIMtpC8ServiceVec::SetWaitFlag;

__aicore__ inline GlobalTensor<int32_t> Ints(GM_ADDR p)
{
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(p));
    return g;
}

__aicore__ inline void Read(LocalTensor<int32_t> local, GlobalTensor<int32_t> gm, uint32_t count)
{
    if (count) {
        DataCopyPad(local, gm, {1, count * 4U, 0, 0, 0}, {false, 0, 0, 0});
    }
}

__aicore__ inline void Store(GlobalTensor<int32_t> gm, LocalTensor<int32_t> local, uint32_t count)
{
    if (count) DataCopyPad(gm, local, DataCopyExtParams{1, count * 4U, 0, 0, 0});
}

struct IO {
    GlobalTensor<int32_t> ends, actual, first, entries, pool, epochs, state, candidates, counts, bits;
    GlobalTensor<int32_t> snap, topSrc, topDst, topCounts, copySrc, copyDst, copyCount;
    GlobalTensor<int32_t> offloaded, capacity, flags, routeCounts;
    GlobalTensor<uint32_t> pages;
    GlobalTensor<int32_t> hitMaps;
};

// UB per request: four TopK arrays, three bitmaps/slot lists and a small
// stream buffer for fills. The two score and plan phases never share UB.
class Planner {
    static constexpr int kPageWords = qlih::ARCH22_PAGE_WORDS;
    static constexpr int kTile = 1024;
    static constexpr int kBits = 4 * kUnion;
    static constexpr int kOld = kBits + kWords;
    static constexpr int kList = kOld + kWords;
    static constexpr int kPages = kList + kCandidates;
    static constexpr int kFillSrc = kPages + kPageWords;
    static constexpr int kFillDst = kFillSrc + kTile;
    static constexpr int kMeta = kFillDst + kTile;
    static constexpr int kSize = kMeta + 32;
    static_assert(kSize * sizeof(int32_t) < 192 * 1024);

public:
    IO io;
    QlihTilingData t;

    __aicore__ inline void Run(TPipe &pipe, int active, bool valid, bool hasFour)
    {
        pipe.InitBuffer(buf, kSize * sizeof(int32_t));
        ub = buf.Get<int32_t>();
        auto ptr = reinterpret_cast<__ubuf__ int32_t *>(ub.GetPhyAddr());
        plan.sources = ptr;
        plan.slots = ptr + kUnion;
        plan.ids = ptr + 2 * kUnion;
        plan.dest = ptr + 3 * kUnion;
        plan.used = reinterpret_cast<__ubuf__ uint32_t *>(ptr + kBits);
        plan.previous = reinterpret_cast<__ubuf__ uint32_t *>(ptr + kOld);
        plan.candidates = ptr + kList;
        const uint32_t lane = GetBlockIdx();
        const uint32_t stride = 2U * GetBlockNum();
        // This guard is uniform across all AIVs, including those with no
        // active request or no four-route row assigned to their lane.
        if (active && hasFour && !t.stage) {
            PublishHits(lane, stride, active);
            SyncAll();
        }
        const int tail = active ? io.ends.GetValue(active - 1) : 0;
        for (uint32_t b = lane; b < t.batchSize; b += stride) {
            const int begin = b && b < active ? io.ends.GetValue(b - 1) : 0;
            const int end = b < active ? io.ends.GetValue(b) : 0;
            const int row = b < active ? io.entries.GetValue(b) : -1;
            const bool sink = t.poolEpochs && row == int(t.poolSize) - 1 && io.epochs.GetValue(row) == -1;
            const bool skip = sink || b >= active || t.stage;
            int mode = Skip;
            copied = 0;
            for (int j = 0; j < 8; ++j) ub.SetValue(kMeta + j, 0);
            if (!valid) mode = -1;
            else if (!skip) mode = Prepare(b, row, begin, end - begin, active);
            if (mode < 0 || skip) {
                copied = 0;
                ClearRange(begin, end);
            }
            ub.SetValue(kMeta, mode);
            ub.SetValue(kMeta + 8, copied);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            Store(io.snap[b * 8], ub[kMeta], 8);
            Store(io.copyCount[b], ub[kMeta + 8], 1);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        }
        for (uint32_t r = tail + lane; r < t.totalQueryRows; r += stride) ClearRange(r, r + 1);
    }

private:
    TBuf<TPosition::VECCALC> buf;
    LocalTensor<int32_t> ub;
    Merge plan;
    int copied;

    // Pair0 is unused by QLIH's score/LD epilogue. Each (batch, route)
    // publishes its own packed bitmap and one error word in this workspace.
    // Align the DMA pitch even when the caller's bitmap width is not aligned.
    static constexpr uint32_t kMaxPitch = (kWords + 8U) & ~7U;
    static_assert(kRoutes * kMaxPitch <= MtpC8Workspace::PAIR_CAPACITY);
    static_assert(kRoutes * kMaxPitch <= kUnion);
    // Reuse the planner arena while no owner is reading its rank lists.
    // Slot -1 maps to the guard word immediately before the first flag.
    // The error flag occupies the first bit of the trailing status word.
    static constexpr uint32_t kFlags = 8U;
    static constexpr uint32_t kPacked = kFlags + kMaxPitch * 32U;
    static constexpr uint32_t kRouteSlots = kPacked + kMaxPitch;
    static_assert(kRouteSlots + kTop <= kSize);

    __aicore__ inline uint32_t Pitch() const
    {
        return (t.bitmapWords + 8U) & ~7U;
    }

    __aicore__ inline void PublishHits(uint32_t lane, uint32_t stride, int active)
    {
        const uint32_t pitch = Pitch();
        for (uint32_t i = lane; i < uint32_t(active) * kRoutes; i += stride) {
            const uint32_t b = i / kRoutes;
            const int begin = b ? io.ends.GetValue(b - 1) : 0;
            if (io.ends.GetValue(b) - begin != kRoutes ||
                io.offloaded.GetValue(b) <= 0 || !io.flags.GetValue(b)) continue;
            const int row = io.entries.GetValue(b);
            if (row < 0 || row >= int(t.poolSize) ||
                (t.poolEpochs && row == int(t.poolSize) - 1 && io.epochs.GetValue(row) == -1)) continue;

            const int route = begin + int(i % kRoutes);
            const int misses = io.routeCounts.GetValue(uint64_t(route) * MtpC8Workspace::ROUTE_COUNT_STRIDE);
            // The owner rejects invalid prefix lengths before reading any maps.
            if (misses < 0 || misses > kTop) continue;
            const int filled = io.first.GetValue(b) == 1 ? 0 : io.state.GetValue(uint64_t(row) * 4 + 2);

            if (misses == kTop && uint32_t(filled) <= t.bitmapWords * 32U) {
                Duplicate(ub[kPacked], 0, pitch);
            } else {
                auto *scratch = reinterpret_cast<__ubuf__ int32_t *>(ub.GetPhyAddr());
                const uint32_t count = pitch * 32U;
                Read(ub[kRouteSlots], io.topDst[uint64_t(route) * kTop], kTop);
                Duplicate(ub[kFlags], 0, count);
                SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
                SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
                const uint32_t limit = static_cast<uint32_t>(filled);
                bool bad = limit > t.bitmapWords * 32U;
                if (!bad) {
                    for (int j = misses; j < kTop; ++j) {
                        const uint32_t index = uint32_t(scratch[kRouteSlots + j]) + 1U;
                        if (index > limit) {
                            bad = true;
                            break;
                        }
                        scratch[kFlags - 1U + index] = 1;
                    }
                }
                if (bad) scratch[kFlags + t.bitmapWords * 32U] = 1;
                SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
                CompareScalar(ub[kPacked].ReinterpretCast<uint8_t>(), ub[kFlags], 1, CMPMODE::EQ, count);
            }
            SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
            Store(io.hitMaps[uint64_t(i) * pitch], ub[kPacked], pitch);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            SetWaitFlag<HardEvent::S_MTE2>(HardEvent::S_MTE2);
        }
    }

    __aicore__ inline void CombineHits()
    {
        const uint32_t pitch = Pitch() * 2U;
        const uint32_t count = t.bitmapWords * 2U;
        auto maps = ub[kUnion].ReinterpretCast<uint16_t>();
        SetWaitFlag<HardEvent::MTE2_V>(HardEvent::MTE2_V);
        Or(maps, maps, maps[pitch], count);
        Or(maps[2U * pitch], maps[2U * pitch], maps[3U * pitch], count);
        PipeBarrier<PIPE_V>();
        Or(ub[kBits].ReinterpretCast<uint16_t>(), maps, maps[2U * pitch], count);
    }

    __aicore__ inline void ClearRange(int begin, int end)
    {
        if (end <= begin) return;
        Duplicate(ub, -1, kTop);
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        ub.SetValue(kMeta + 16, 0);
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        for (int r = begin; r < end; ++r) {
            Store(io.topSrc[r * kTop], ub, kTop);
            Store(io.topDst[r * kTop], ub, kTop);
            Store(io.topCounts[r], ub[kMeta + 16], 1);
        }
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
    }

    // Only gather whole 256-byte repeats. The tail is disjoint and remains
    // scalar, so no offset can come from an uninitialised rank or padding.
    __aicore__ inline void ResolveFour()
    {
        constexpr int lanes = 256 / sizeof(int32_t);
        auto offsets = ub.ReinterpretCast<uint32_t>();
        SetWaitFlag<HardEvent::S_V>(HardEvent::S_V);
        for (int r = 0; r < kRoutes; ++r) {
            const int bulk = plan.lengths[r] & -lanes;
            if (bulk) {
                ShiftLeft(offsets[r * kTop], ub[kUnion + r * kTop].ReinterpretCast<uint32_t>(), 2U, bulk);
            }
        }
        PipeBarrier<PIPE_V>();
        for (int r = 0; r < kRoutes; ++r) {
            const int bulk = plan.lengths[r] & -lanes;
            if (bulk) {
                Gather(ub[kUnion + r * kTop].ReinterpretCast<float>(), ub[3 * kUnion].ReinterpretCast<float>(),
                       offsets[r * kTop], 0U, bulk);
            }
            for (int j = bulk; j < plan.lengths[r]; ++j) {
                const int i = r * kTop + j;
                plan.slots[i] = plan.dest[plan.slots[i]];
            }
        }
        SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
    }

    __aicore__ inline int Prepare(uint32_t b, int row, int begin, int q, int active)
    {
        if (row < 0 || row >= int(t.poolSize) || q < 1 || q > kRoutes || !io.flags.GetValue(b)) return -1;
        for (int i = 0; i < active; ++i) {
            if (i != int(b) && io.entries.GetValue(i) == row) return -1;
        }
        const int epoch = io.epochs.GetValue(t.poolEpochs ? row : b);
        const int a = io.actual.GetValue(b);
        const int off = io.offloaded.GetValue(b);
        const int c = io.capacity.GetValue(b);
        const bool first = io.first.GetValue(b) == 1;
        if (epoch < 0 || c < 0 || c > int(t.bitmapWords * 32) || off < 0 || off > a) return -1;
        ub.SetValue(kMeta + 1, row);
        ub.SetValue(kMeta + 2, epoch);
        ub.SetValue(kMeta + 3, q);
        ub.SetValue(kMeta + 4, a);
        ub.SetValue(kMeta + 5, c);
        ub.SetValue(kMeta + 6, (1 << q) - 1);
        ub.SetValue(kMeta + 7, off);
        const int mode = !off ? (first ? Clear : Skip) :
                         off < c ? (first ? Fill : Append) : (first ? Rebuild : Steady);
        if (!off) {
            for (int j = 0; j < q; ++j) ub.SetValue(kMeta + 16 + j, 0);
            SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
            Store(io.topCounts[begin], ub[kMeta + 16], q);
            SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
            if (first) {
                Duplicate(ub[kBits], 0, t.bitmapWords);
                SetWaitFlag<HardEvent::V_MTE3>(HardEvent::V_MTE3);
                Store(io.bits[row * t.bitmapWords], ub[kBits], t.bitmapWords);
                SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
            }
            return mode;
        }
        const int filled = first ? 0 : io.state.GetValue(row * 4 + 2);
        plan.cursor = first ? 0 : io.state.GetValue(row * 4 + 3);
        if (!c || (!first && (io.state.GetValue(row * 4) != epoch || io.state.GetValue(row * 4 + 1) != 1)) ||
            filled < 0 || (mode == Steady ? filled != c : filled > off) ||
            plan.cursor < 0 || plan.cursor >= c) return -1;
        plan.routes = q;
        plan.capacity = c;
        plan.candidateCount = mode == Steady ? io.counts.GetValue(row) : 0;
        if (plan.candidateCount < 0 || plan.candidateCount > kCandidates) return -1;
        for (int j = 0; j < q; ++j) {
            const int n = io.routeCounts.GetValue((begin + j) * MtpC8Workspace::ROUTE_COUNT_STRIDE);
            if (n < 0 || n > kTop) return -1;
            plan.lengths[j] = n;
            ub.SetValue(kMeta + 16 + j, n);
        }
        if (q != kRoutes) Duplicate(ub[kBits], 0, t.bitmapWords);
        for (int j = 0; j < q; ++j) {
            Read(ub[j * kTop], io.topSrc[(begin + j) * kTop], plan.lengths[j]);
        }
        if (q == kRoutes) {
            Read(ub[kUnion], io.hitMaps[uint64_t(b) * kRoutes * Pitch()], kRoutes * Pitch());
            CombineHits();
        } else {
            Read(ub[kUnion], io.topDst[begin * kTop], q * kTop);
        }
        if (mode == Steady) {
            Read(ub[kOld], io.bits[row * t.bitmapWords], t.bitmapWords);
            Read(ub[kList], io.candidates[row * kCandidates], plan.candidateCount);
        } else {
            const uint32_t stride = MtpC8Workspace::OffloadBitmapStride(t.sourceCapacity, t.kvBlockSize);
            const uint32_t count = (a / t.kvBlockSize + 31U) / 32U;
            DataCopyPad(ub[kPages].ReinterpretCast<uint32_t>(), io.pages[b * stride],
                        DataCopyExtParams{1, count * 4U, 0, 0, 0}, DataCopyPadExtParams<uint32_t>{false, 0, 0, 0});
        }
        SetWaitFlag<HardEvent::MTE2_S>(HardEvent::MTE2_S);
        SetWaitFlag<HardEvent::V_S>(HardEvent::V_S);
        if (q == kRoutes) {
            for (int r = 0; r < kRoutes; ++r) {
                if (ub.GetValue(kUnion + r * Pitch() + t.bitmapWords)) return -1;
            }
        } else if (!plan.MarkHits(filled)) {
            return -1;
        }
        const int n = plan.MergePrefixes(a);
        if (n < 0) return -1;
        if (mode == Steady) {
            if (!plan.AssignSteady(n)) return -1;
            copied = n;
        } else if (!ColdPlan(b, row, mode, n, filled, a, off)) {
            return -1;
        }
        if (q == kRoutes && (plan.lengths[0] | plan.lengths[1] | plan.lengths[2] | plan.lengths[3]) >= 64) {
            ResolveFour();
        } else {
            plan.ResolveRanks();
        }
        SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
        if (mode == Steady || mode == Rebuild) {
            Store(io.copySrc[b * kPlan], ub[2 * kUnion], n);
            Store(io.copyDst[b * kPlan], ub[3 * kUnion], n);
        }
        Store(io.bits[row * t.bitmapWords], ub[kBits], t.bitmapWords);
        Store(io.topCounts[begin], ub[kMeta + 16], q);
        for (int j = 0; j < q; ++j) {
            Store(io.topDst[(begin + j) * kTop], ub[kUnion + j * kTop], plan.lengths[j]);
        }
        SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
        SetWaitFlag<HardEvent::MTE3_MTE2>(HardEvent::MTE3_MTE2);
        SetWaitFlag<HardEvent::MTE3_V>(HardEvent::MTE3_V);
        return mode;
    }

    // Rebuild publishes the sorted TopK union first, then fills remaining
    // slots in source order. Partial fills and appends use source order
    // throughout. Only selected slots are protected from the following FE.
    __aicore__ inline bool ColdPlan(uint32_t b, int row, int mode, int n, int filled, int a, int off)
    {
        const bool rebuild = mode == Rebuild;
        const int want = rebuild ? plan.capacity : off - filled;
        if (n > want) return false;
        if (rebuild) {
            for (int i = 0; i < n; ++i) {
                plan.dest[i] = i;
                plan.Protect(i);
            }
            copied = n;
        }
        int matched = 0;
        int buffered = 0;
        const int pageSize = t.kvBlockSize;
        for (int page = 0; page < a / pageSize && copied < want; ++page) {
            if (!(uint32_t(ub.GetValue(kPages + page / 32)) & (1U << (page & 31)))) continue;
            for (int i = 0; i < pageSize && copied < want; ++i) {
                const int x = page * pageSize + i;
                if (mode == Append && io.pool.GetValue(uint64_t(row) * t.sourceCapacity + x) != INT32_MIN) continue;
                const int dst = filled + copied;
                if (matched < n && x == plan.ids[matched]) {
                    ++matched;
                    if (rebuild) continue;
                    plan.dest[matched - 1] = dst;
                    plan.Protect(dst);
                }
                ub.SetValue(kFillSrc + buffered, x);
                ub.SetValue(kFillDst + buffered, dst);
                ++copied;
                if (++buffered == kTile || copied == want) {
                    const int offset = b * kPlan + copied - buffered;
                    SetWaitFlag<HardEvent::S_MTE3>(HardEvent::S_MTE3);
                    Store(io.copySrc[offset], ub[kFillSrc], buffered);
                    Store(io.copyDst[offset], ub[kFillDst], buffered);
                    SetWaitFlag<HardEvent::MTE3_S>(HardEvent::MTE3_S);
                    buffered = 0;
                }
            }
        }
        return want == copied && (rebuild || matched == n);
    }
};
}  // namespace qlih22
