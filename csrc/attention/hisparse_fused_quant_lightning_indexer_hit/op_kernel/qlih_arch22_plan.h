// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

// The source-sorted miss prefix of each route is produced by the INT8 LD
// epilogue. One AIV owns the merge and slot allocation for a request. Only
// FE may commit the resulting plan to the forward / reverse maps.
namespace qlih22 {
constexpr int kTop = 2048;
constexpr int kRoutes = 4;
constexpr int kUnion = kRoutes * kTop;
constexpr int kPlan = 32768;
constexpr int kWords = kPlan / 32;
constexpr int kCandidates = 1024;
enum Mode { Skip = 0, Clear = 1, Fill = 2, Append = 3, Rebuild = 4, Steady = 5 };

struct Merge {
    __ubuf__ int32_t *sources;    // [Q, K], only the miss prefix is read
    __ubuf__ int32_t *slots;      // [Q, K], initially -1 for misses
    __ubuf__ int32_t *ids;        // sorted union
    __ubuf__ int32_t *dest;
    __ubuf__ uint32_t *used;
    __ubuf__ const uint32_t *previous;
    __ubuf__ const int32_t *candidates;
    int lengths[kRoutes];
    int routes, capacity, candidateCount, cursor;

    __aicore__ inline bool Test(__ubuf__ const uint32_t *set, int slot) const
    {
        return (set[slot >> 5] & (1U << (slot & 31))) != 0;
    }

    __aicore__ inline void Protect(int slot)
    {
        used[slot >> 5] |= 1U << (slot & 31);
    }

    __aicore__ inline bool MarkHits(int filled)
    {
        for (int r = 0; r < routes; ++r) {
            if (lengths[r] < 0 || lengths[r] > kTop) return false;
            for (int i = lengths[r]; i < kTop; ++i) {
                const int slot = slots[r * kTop + i];
                if (slot == -1) continue;  // resident / padding
                if (slot < 0 || slot >= filled) return false;
                Protect(slot);
            }
        }
        return true;
    }

    // Heads are cached in scalar registers. Only the routes that emitted the
    // last minimum advance. The sentinel cannot be a valid source.
    __aicore__ inline int LoadHead(int pos, int end, int last, int length) const
    {
        if (pos == end) return length;
        const int id = sources[pos];
        return id > last && id < length ? id : -1;
    }

    __aicore__ inline int MergeFour(int length)
    {
        int p0 = 0, p1 = kTop, p2 = 2 * kTop, p3 = 3 * kTop;
        const int e0 = lengths[0], e1 = p1 + lengths[1], e2 = p2 + lengths[2], e3 = p3 + lengths[3];
        int h0 = LoadHead(p0, e0, -1, length);
        int h1 = LoadHead(p1, e1, -1, length);
        int h2 = LoadHead(p2, e2, -1, length);
        int h3 = LoadHead(p3, e3, -1, length);
        int n = 0;
        while (true) {
            const int a = h0 < h1 ? h0 : h1;
            const int b = h2 < h3 ? h2 : h3;
            const int next = a < b ? a : b;
            if (next == length) return n;
            if (next < 0 || n == capacity) return -1;
            if (h0 == next) {
                slots[p0++] = n;
                h0 = LoadHead(p0, e0, next, length);
            }
            if (h1 == next) {
                slots[p1++] = n;
                h1 = LoadHead(p1, e1, next, length);
            }
            if (h2 == next) {
                slots[p2++] = n;
                h2 = LoadHead(p2, e2, next, length);
            }
            if (h3 == next) {
                slots[p3++] = n;
                h3 = LoadHead(p3, e3, next, length);
            }
            ids[n++] = next;
        }
    }

    // Replace each prefix position with its rank. A shared source has one
    // destination even when all four causal queries selected it.
    __aicore__ inline int MergePrefixes(int length)
    {
        if (routes == kRoutes) return MergeFour(length);
        int pos[kRoutes] = {};
        int n = 0;
        while (true) {
            int next = length;
            for (int r = 0; r < routes; ++r) {
                if (pos[r] == lengths[r]) continue;
                const int id = sources[r * kTop + pos[r]];
                if (id < 0 || id >= length || (n && id <= ids[n - 1])) return -1;
                if (id < next) next = id;
            }
            if (next == length) return n;
            if (n == capacity) return -1;
            for (int r = 0; r < routes; ++r) {
                const int ix = r * kTop + pos[r];
                if (pos[r] < lengths[r] && sources[ix] == next) {
                    slots[ix] = n;
                    ++pos[r];
                }
            }
            ids[n++] = next;
        }
    }

    // Scan [begin, end) in slot order. Split at the cursor to preserve the
    // original cyclic order even if both endpoints are in the same word.
    __aicore__ inline int ScanWords(int begin, int end, bool wasUsed, int got, int n)
    {
        for (int base = begin & ~31; base < end && got < n; base += 32) {
            const int word = base >> 5;
            uint32_t taken = used[word];
            const uint32_t old = previous[word];
            uint32_t mask = ~taken & (wasUsed ? old : ~old);
            if (base < begin) mask &= ~0U << (begin - base);
            if (end - base < 32) mask &= (1U << (end - base)) - 1U;
            if (!mask) continue;
            do {
                const uint32_t low = mask & (0U - mask);
#if defined(__CCE_AICORE__)
                const int bit = 63U - AscendC::ScalarCountLeadingZero(static_cast<uint64_t>(low));
#else
                const int bit = __builtin_ctz(low);
#endif
                dest[got++] = base + bit;
                taken |= low;
                mask &= mask - 1U;
            } while (mask && got < n);
            used[word] = taken;
        }
        return got;
    }

    __aicore__ inline bool AssignSteady(int n)
    {
        int got = 0;
        for (int i = 0; i < candidateCount && got < n; ++i) {
            const int slot = candidates[i];
            if (slot < 0 || slot >= capacity || Test(used, slot)) continue;
            Protect(slot);
            dest[got++] = slot;
        }
        // First scan slots unused in both steps, then slots used only in
        // the previous step. Never evict a current hit or reuse a target.
        for (int phase = 0; phase < 2 && got < n; ++phase) {
            if (routes == kRoutes) {
                got = ScanWords(cursor, capacity, phase != 0, got, n);
                got = ScanWords(0, cursor, phase != 0, got, n);
                continue;
            }
            int slot = cursor;
            for (int i = 0; i < capacity && got < n; ++i) {
                if (!Test(used, slot) && Test(previous, slot) == (phase != 0)) {
                    Protect(slot);
                    dest[got++] = slot;
                }
                if (++slot == capacity) slot = 0;
            }
        }
        return got == n;
    }

    __aicore__ inline void ResolveRanks()
    {
        for (int r = 0; r < routes; ++r) {
            for (int i = 0; i < lengths[r]; ++i) {
                int j = r * kTop + i;
                slots[j] = dest[slots[j]];
            }
        }
    }
};
}  // namespace qlih22
