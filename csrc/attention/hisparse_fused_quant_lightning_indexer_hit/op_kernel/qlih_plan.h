#pragma once
#include "qlih_parallel.h"

namespace qlih {
// uint16 ranks store merged positions (0..8191), never source ids.
// TEMP first holds sorted sources, the inter-route union and per-route
// hit masks. After rank remapping reuse the front for candidate positions.
constexpr int CONFIG = UB_BYTES / sizeof(int) - 64;
constexpr int TEMP = CAP / 2 + 2 * CAP;
constexpr int CANDIDATES = TEMP + 2 * CAP;
constexpr int STAGED_DST = TEMP + 3 * CAP;  // Packed per-route masks + one error word.
static_assert(MAX_ROUTES * ((BIT_WORDS + 8) & ~7) <= CAP);
static_assert(STAGED_DST + CAP <= TEMP + PLAN);
constexpr int PROTECTED = TEMP + PLAN;
constexpr int MASKS = PROTECTED + BIT_WORDS;
constexpr int OFFSETS = MASKS + CAP / WARP;
constexpr int SUMS = OFFSETS + CAP / WARP;
constexpr int ERROR_FLAG = SUMS + WARPS + 1;
constexpr int ROUTE_LENGTHS = ERROR_FLAG + 1;
constexpr int METADATA = ROUTE_LENGTHS + MAX_ROUTES;
constexpr int PREVIOUS = CANDIDATES + 1024;
constexpr int CHOSEN = PREVIOUS + LANES;
static_assert(CHOSEN + 8 * LANES <= STAGED_DST);
// Only short unions with <= 16K slots are staged. One lane owns a
// whole 32-slot word in PREVIOUS and the matching 32 bytes in CHOSEN.
static_assert(2 * CAP / WARP <= LANES);
static_assert(PREVIOUS + 2 * CAP / WARP <= CHOSEN);
static_assert(2 * CAP <= TEMP);
static_assert(METADATA + 8 <= CONFIG && CAP <= 65535);

__simt_callee__ inline bool Marked(__ubuf__ const int *bits, int slot)
{
    return (static_cast<uint32_t>(bits[slot >> 5]) >> (slot & 31)) & 1U;
}

__simt_callee__ inline void Mark(__ubuf__ int *bits, int slot)
{
    asc_atomic_or(bits + (slot >> 5), static_cast<int>(1U << (slot & 31)));
}

__simt_callee__ inline void BallotTo(__ubuf__ uint32_t *masks, int i, bool keep)
{
    const uint32_t mask = asc_ballot(int(keep));
    if (!(i & 31)) masks[i >> 5] = mask;
}

__simt_callee__ inline void FilterPrepared(__ubuf__ int *work, int count, int &lo, int &hi)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    auto bits = work + PROTECTED;
    // Preparation removed invalid slots and later duplicates. Exactly
    // 32 ballot words preserve the complete 1024-entry FE ordering.
    static_assert(LANES * 2 == 1024);
    lo = tid < count ? work[CANDIDATES + tid] : -1;
    hi = tid + LANES < count ? work[CANDIDATES + tid + LANES] : -1;
    if (lo >= 0 && Marked(bits, lo)) lo = -1;
    if (hi >= 0 && Marked(bits, hi)) hi = -1;
    BallotTo(masks, tid, lo >= 0);
    BallotTo(masks, tid + LANES, hi >= 0);
}

__simt_callee__ inline void ScanPrepared(__ubuf__ int *work, int tid)
{
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    if (tid < WARP) {
        int n = __popc(masks[tid]), sum = n;
        for (int d = 1; d < WARP; d <<= 1) {
            int left = asc_shfl_up(sum, d, WARP);
            if (tid >= d) sum += left;
        }
        work[OFFSETS + tid] = sum - n;
        if (tid == WARP - 1) work[SUMS + WARPS] = sum;
    }
}

__simt_callee__ inline void AssignPrepared(__ubuf__ int *work, __ubuf__ int *dst, int need, int lo, int hi)
{
    const int tid = threadIdx.x;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    // Each valid slot occurs once. One byte per slot avoids a contended
    // atomic OR when several selected slots share the same bitmap word.
    auto chosen = reinterpret_cast<__ubuf__ uint8_t *>(work + CHOSEN);
    if (lo >= 0) {
        int j = MaskRank(masks, work + OFFSETS, tid);
        if (j < need) {
            dst[j] = lo;
            chosen[lo] = 1;
        }
    }
    if (hi >= 0) {
        int j = MaskRank(masks, work + OFFSETS, tid + LANES);
        if (j < need) {
            dst[j] = hi;
            chosen[hi] = 1;
        }
    }
}

__simt_callee__ inline void ProtectPrepared(__ubuf__ int *work)
{
    const int tid = threadIdx.x;
    auto bits = work + PROTECTED;
    if (tid < work[CONFIG + 8]) {
        uint32_t mask = 0;
        for (int j = 0; j < 8; ++j) {
            uint32_t bytes = work[CHOSEN + tid * 8 + j];
            mask |= ((bytes * 0x01020408U) >> 24) << (4 * j);
        }
        bits[tid] |= static_cast<int>(mask);
    }
}

// Warp 0 scans per-warp union counts, while warp 1 scans 32
// candidate masks. Sums stay live until the caller's scatter barrier.
__simt_callee__ inline int PlanPrefix(__ubuf__ int *work, int value, int &total, bool fuse)
{
    auto sums = work + SUMS;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int sum = value;
    for (int d = 1; d < WARP; d <<= 1) {
        int left = asc_shfl_up(sum, d, WARP);
        if (lane >= d) sum += left;
    }
    if (lane == WARP - 1) sums[warp] = sum;
    asc_syncthreads();
    if (!warp) {
        int part = lane < WARPS ? sums[lane] : 0;
        for (int d = 1; d < WARP; d <<= 1) {
            int left = asc_shfl_up(part, d, WARP);
            if (lane >= d) part += left;
        }
        if (lane < WARPS) sums[lane] = part;
    } else if (warp == 1 && fuse) {
        ScanPrepared(work, lane);
    }
    asc_syncthreads();
    total = sums[WARPS - 1];
    return sum - value + (warp ? sums[warp - 1] : 0);
}

// For the 64K and 128K shapes, index the union directly by source id.
// A consecutive segment of words belongs to one lane. An odd segment size
// avoids a 16-way UB bank conflict for the common 128K pitch.
constexpr int UNION_WORDS = 4096;
static_assert(TEMP + CAP + 2 * UNION_WORDS <= CANDIDATES);

__simt_callee__ inline int IndexMisses(__ubuf__ int *work, int q, int words, int &got)
{
    const int tid = threadIdx.x;
    auto raw = work + TEMP;
    auto bits = raw + CAP;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(bits);
    auto offsets = bits + UNION_WORDS;
    auto ids = work + CAP / 2;
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    auto sizes = work + ROUTE_LENGTHS;
    // Each route gets its own UB bitset. The ID and destination arrays
    // are dead until Prefix synchronizes the per-word OR reduction.
    static_assert(2 * UNION_WORDS <= CAP);
    static_assert(LANES == 512 && MAX_ROUTES == 4);
    const int stride = q == 2 ? LANES / 2 : LANES / 4;
    const int route = q == 2 ? (tid >> 8) : (tid >> 7);
    const int first = route * TOPK + (tid & (stride - 1));
    const int limit = route * TOPK + (route < q ? sizes[route] : 0);
    auto other = reinterpret_cast<__ubuf__ uint32_t *>(ids);
    auto local = route < 2 ? masks + route * UNION_WORDS : other + (route - 2) * UNION_WORDS;
    const int start = route * TOPK;
    // Group each sorted run of <=32 sources under its first
    // entry. No two lanes in a route update the same word.
    if (!work[CONFIG + 11]) {
        for (int i = tid; i < words; i += LANES) {
            masks[i] = masks[i + UNION_WORDS] = 0;
            if (q > 2) other[i] = other[i + UNION_WORDS] = 0;
        }
        asc_syncthreads();
    }
    for (int j = first; j < limit; j += stride) {
        int src = raw[j];
        int word = src >> 5;
        if (j != start && (raw[j - 1] >> 5) == word) continue;
        uint32_t mask = 1U << (src & 31);
        for (int next = j + 1; next < limit && (raw[next] >> 5) == word; ++next)
            mask |= 1U << (raw[next] & 31);
        local[word] = mask;
    }
    asc_syncthreads();
    // The hit masks are final here. The FE filters need no union
    // cardinality until placement. Share the prefix and scatter barriers.
    const int count = work[CONFIG + 11] ? work[METADATA + 4] : 0;
    const bool fuse = work[CONFIG + 11] && work[METADATA + 5] == 5 && count > 0 && count <= 1024;
    int lo = -1, hi = -1;
    if (fuse) FilterPrepared(work, count, lo, hi);
    const int width = ((words + LANES - 1) / LANES) | 1;
    const int begin = tid * width;
    const int end = begin + width < words ? begin + width : words;
    int size = 0, unique = 0;
    for (int i = begin; i < end; ++i) {
        uint32_t word = masks[i] | masks[i + UNION_WORDS];
        if (q > 2) word |= other[i] | other[i + UNION_WORDS];
        masks[i] = word;
        size += __popc(word);
    }
    int pos = PlanPrefix(work, size, unique, fuse);
    for (int i = begin; i < end; ++i) {
        uint32_t word = masks[i];
        offsets[i] = pos;
        while (word) {
            const uint32_t bit = word & (0U - word);
            ids[pos++] = i * 32 + __popc(bit - 1U);
            word &= word - 1U;
        }
    }
    if (fuse) {
        int ok = work[SUMS + WARPS];
        got = ok < unique ? ok : unique;
        AssignPrepared(work, ids + CAP, unique, lo, hi);
    }
    asc_syncthreads();
    if (fuse) {
        ProtectPrepared(work);
        // Without Supplement, each word is published by the same
        // thread that wrote it. Only Supplement reads across lanes.
        if (got < unique) asc_syncthreads();
    }
    if (work[CONFIG + 11] && work[METADATA + 5] == 5) return unique;
    for (int j = first; j < limit; j += stride) {
        rank[j] = static_cast<uint16_t>(MaskRank(masks, offsets, raw[j]));
    }
    asc_syncthreads();
    return unique;
}

// All rows are sorted on their miss prefix. Give the same id on different
// routes a deterministic order, then compress equal runs in one scan.
__simt_callee__ inline int Merge(__ubuf__ int *work, int q)
{
    const int tid = threadIdx.x;
    auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
    auto ids = work + CAP / 2;
    auto raw = work + TEMP;
    auto merged = raw + CAP;
    auto index = merged + CAP;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    int n[4];
    int total = 0, nonempty = 0;
    for (int r = 0; r < q; ++r) {
        n[r] = work[ROUTE_LENGTHS + r];
        total += n[r];
        nonempty += n[r] != 0;
    }
    if (nonempty == 1) {
        // A single nonempty prefix is already sorted and unique.
        for (int r = 0; r < q; ++r) {
            for (int i = tid; i < n[r]; i += LANES) {
                ids[i] = raw[r * TOPK + i];
                rank[r * TOPK + i] = static_cast<uint16_t>(i);
            }
        }
    }
    asc_syncthreads();
    if (nonempty <= 1) return total;
    for (int r = 0; r < q; ++r) {
        for (int i = tid; i < n[r]; i += LANES) {
            int j = r * TOPK + i;
            int x = raw[j];
            int pos = i;
            for (int other = 0; other < q; ++other) {
                if (other != r) pos += LowerBound(raw + other * TOPK, n[other], x + (other < r));
            }
            rank[j] = static_cast<uint16_t>(pos);
            merged[pos] = x;
        }
    }
    asc_syncthreads();
    for (int base = 0; base < total; base += LANES) {
        int j = base + tid;
        BallotTo(masks, j, j < total && (!j || merged[j] != merged[j-1]));
    }
    asc_syncthreads();
    int unique = ScanMasks(masks, work + OFFSETS, (total + 31) / 32, work + SUMS);
    for (int j = tid; j < total; j += LANES) {
        int pos = MaskRank(masks, work + OFFSETS, j);
        bool head = !j || merged[j] != merged[j-1];
        if (head) ids[pos] = merged[j];
        index[j] = pos + int(head) - 1;
    }
    asc_syncthreads();
    for (int r = 0; r < q; ++r) {
        for (int i = tid; i < n[r]; i += LANES) {
            int j = r * TOPK + i;
            rank[j] = static_cast<uint16_t>(index[rank[j]]);
        }
    }
    asc_syncthreads();
    return unique;
}

__simt_callee__ inline int TakePrepared(__ubuf__ int *work, __ubuf__ int *dst, int need, int count)
{
    int lo, hi;
    FilterPrepared(work, count, lo, hi);
    asc_syncthreads();
    ScanPrepared(work, threadIdx.x);
    asc_syncthreads();
    int ok = work[SUMS + WARPS];
    AssignPrepared(work, dst, need, lo, hi);
    asc_syncthreads();
    ProtectPrepared(work);
    asc_syncthreads();
    return ok < need ? ok : need;
}

// Preserve FE order even for a malformed list with duplicate or stale slots.
// The bitmap is the union of hits from *all* routes, not just the first one.
__simt_callee__ inline int TakeCandidates(__ubuf__ int *work, __ubuf__ int *dst, int need,
    int c, __gm__ const int *candidates, int count)
{
    if (count <= 0 || count > 1024 || !need) return 0;
    if (work[CONFIG + 11]) return TakePrepared(work, dst, need, count);
    int tid = threadIdx.x;
    auto first = reinterpret_cast<__ubuf__ uint32_t *>(work + TEMP);
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    auto bits = work + PROTECTED;
    bool staged = work[CONFIG + 3] <= 32 * UNION_WORDS && work[CONFIG + 8] <= 2 * CAP / WARP;
    for (int i = tid; i < c; i += LANES) first[i] = 1024;
    asc_syncthreads();
    for (int i = tid; i < count; i += LANES) {
        int slot = staged ? work[CANDIDATES + i] : L2Load(candidates + i);
        if (slot >= 0 && slot < c && !Marked(bits, slot)) asc_atomic_min(first + slot, uint32_t(i));
    }
    asc_syncthreads();
    for (int base = 0; base < count; base += LANES) {
        int i = base + tid;
        int slot = i < count ? (staged ? work[CANDIDATES + i] : L2Load(candidates + i)) : -1;
        BallotTo(masks, i, slot >= 0 && slot < c && first[slot] == uint32_t(i));
    }
    asc_syncthreads();
    int ok = ScanMasks(masks, work + OFFSETS, (count + 31) / 32, work + SUMS);
    for (int i = tid; i < count; i += LANES) {
        if ((masks[i >> 5] >> (i & 31)) & 1U) {
            int j = MaskRank(masks, work + OFFSETS, i);
            if (j < need) {
                int slot = staged ? work[CANDIDATES + i] : L2Load(candidates + i);
                dst[j] = slot;
                Mark(bits, slot);
            }
        }
    }
    asc_syncthreads();
    return ok < need ? ok : need;
}

// Rotate whole bitmap words in logical order. Only the first and last
// words of the circular stream can be partial. Each lane scans one word,
// keeping previous-usage traffic proportional to C/32 even on a full miss.
__simt_callee__ inline int Supplement(__ubuf__ int *work, __ubuf__ int *dst, int need, int got,
    int c, int cursor, __gm__ const int *previous)
{
    if (got >= need) return got;
    int tid = threadIdx.x;
    auto bits = work + PROTECTED;
    const int words = (c + 31) >> 5;
    const int offset = cursor & 31;
    const int first = cursor >> 5;
    const int count = words + (offset != 0);
    for (int phase = 0; phase < 2 && got < need; ++phase) {
        for (int base = 0; base < count && got < need; base += LANES) {
            int i = base + tid;
            int ix = first + i;
            if (ix >= words) ix -= words;
            uint32_t word = 0;
            if (i < count) {
                uint32_t old = static_cast<uint32_t>(work[CONFIG + 11] ? work[PREVIOUS + ix] : L2Load(previous + ix));
                word = (phase ? old : ~old) & ~static_cast<uint32_t>(bits[ix]);
                if (ix == words - 1 && (c & 31)) word &= (1U << (c & 31)) - 1U;
                if (i == 0) word &= ~0U << offset;
                if (i == words) word &= (1U << offset) - 1U;
            }
            int ok = 0;
            int j = got + Prefix(__popc(word), work + SUMS, ok);
            uint32_t claimed = 0;
            while (word && j < need) {
                uint32_t bit = word & (0U - word);
                dst[j++] = ix * 32 + __popc(bit - 1U);
                claimed |= bit;
                word &= word - 1U;
            }
            if (claimed) asc_atomic_or(bits + ix, static_cast<int>(claimed));
            got += ok;
            asc_syncthreads();
        }
    }
    return got;
}

// Cold paths. A rebuild emits selected ids first, then unselected fillers.
// Append emits only absent ids. Filler destinations do not set protection bits.
__simt_callee__ inline int Fill(__ubuf__ int *work, int mode, int n, int filled,
    int a, int kv, int nullBlock, int want, __gm__ const int *resident, __gm__ const int *pool,
    __gm__ int *copySrc, __gm__ int *copyDst)
{
    int tid = threadIdx.x;
    auto ids = work + CAP / 2;
    auto dst = ids + CAP;
    auto masks = reinterpret_cast<__ubuf__ uint32_t *>(work + MASKS);
    int count = mode == 4 ? n : 0;
    for (int i = tid; i < n; i += LANES) {
        dst[i] = mode == 4 ? i : -1;
        if (mode == 4) {
            L2Store(copySrc + i, ids[i]);
            L2Store(copyDst + i, i);
        }
    }
    asc_syncthreads();
    for (int start = 0; start < a && count < want; start += CAP) {
        int span = a - start < CAP ? a - start : CAP;
        for (int base = 0; base < span; base += LANES) {
            int i = base + tid;
            int x = start + i;
            bool take = i < span && L2Load(resident + x / kv) == nullBlock;
            if (take && mode == 3) take = L2Load(pool + x) == EMPTY;
            if (take && mode == 4) {
                int j = LowerBound(ids, n, x);
                take = j == n || ids[j] != x;
            }
            BallotTo(masks, i, take);
        }
        asc_syncthreads();
        int size = ScanMasks(masks, work + OFFSETS, (span + 31) / 32, work + SUMS);
        for (int i = tid; i < span; i += LANES) {
            if ((masks[i >> 5] >> (i & 31)) & 1U) {
                int j = count + MaskRank(masks, work + OFFSETS, i);
                if (j >= want) continue;
                int x = start + i;
                L2Store(copySrc + j, x);
                L2Store(copyDst + j, filled + j);
                if (mode != 4) {
                    int k = LowerBound(ids, n, x);
                    if (k < n && ids[k] == x) dst[k] = filled + j;
                }
            }
        }
        count += size;
        asc_syncthreads();
    }
    for (int i = tid; i < n; i += LANES) {
        if (dst[i] < 0) asc_atomic_or(work + ERROR_FLAG, 1);
        else Mark(work + PROTECTED, dst[i]);
    }
    asc_syncthreads();
    return count >= want && !work[ERROR_FLAG] ? want : -1;
}

// Independent of this step's TopK. The phase before the second SyncAll
// may call this on the same AIV that will consume the metadata in Plan.
__simt_callee__ inline void SetupPlan(
    __ubuf__ int *work, __gm__ const int *resident, __gm__ const int *hot,
    __gm__ const int *state, __gm__ const int *candidateCount, __gm__ int *snap, __gm__ int *copyCount)
{
    const int tid = threadIdx.x;
    auto cfg = work + CONFIG;
    const int row = cfg[0], epoch = cfg[1], q = cfg[2], a = cfg[3], first = cfg[4];
    const int kv = cfg[5], nullBlock = cfg[6], blocks = cfg[7], words = cfg[8];
    if (!tid) {
        work[ERROR_FLAG] = 0;
        work[METADATA + 5] = -1;
        L2Store(copyCount, 0);
        L2Store(snap, -1);
        L2Store(snap + 1, row);
        L2Store(snap + 2, epoch);
        L2Store(snap + 3, q);
        L2Store(snap + 4, a);
        L2Store(snap + 6, cfg[9]);
        asc_threadfence();
    }
    auto meta = work + METADATA;
    if (!first) {
        if (tid < 4) meta[tid] = L2Load(state + tid);
        if (tid == 4) meta[4] = L2Load(candidateCount);
    }
    for (int i = tid; i < words; i += LANES) work[PROTECTED + i] = 0;
    int pages = 0, offloaded = 0;
    for (int base = 0; base < a / kv; base += LANES) {
        int i = base + tid;
        pages += __popc(asc_ballot(int(i < a / kv && L2Load(resident + i) == nullBlock)));
    }
    // The active hot entries must be a prefix. Every warp contributes
    // one count per tile. Count full ballots instead of scanning 32 lanes.
    int active = 0, gap = 0;
    for (int base = 0; base < blocks; base += LANES) {
        int i = base + tid;
        bool used = i < blocks && L2Load(hot + i) != nullBlock;
        if (used && i && L2Load(hot + i - 1) == nullBlock) gap = 1;
        active += __popc(asc_ballot(int(used)));
    }
    auto sums = cfg + 16;
    static_assert(CONFIG + 16 + 2 * WARPS <= UB_BYTES / sizeof(int));
    const int lane = tid & 31;
    bool invalid = asc_ballot(gap) != 0;
    if (lane == 31) {
        sums[tid >> 5] = pages;
        sums[WARPS + (tid >> 5)] = invalid ? -1 : active;
    }
    asc_syncthreads();
    if (a % kv && L2Load(resident + a / kv) == nullBlock) return;
    int c = 0;
    for (int i = 0; i < WARPS; ++i) {
        offloaded += sums[i];
        int part = sums[WARPS + i];
        if (part < 0) invalid = true;
        else c += part;
    }
    offloaded *= kv;
    if (!offloaded) c = 0;
    else {
        if (invalid || c > PLAN / kv) return;
        c *= kv;
        if (c <= 0 || c > words * 32 ||
            (offloaded >= c && (offloaded < TOPK || (c < offloaded && c < q * TOPK)))) return;
    }
    int mode = !offloaded ? (first ? 1 : 0) :
               (offloaded < c ? (first ? 2 : 3) : (first ? 4 : 5));
    if (!tid) {
        L2Store(snap + 5, c);
        L2Store(snap + 7, offloaded);
    }
    int filled = 0, cursor = 0;
    if (offloaded && !first) {
        filled = meta[2];
        cursor = meta[3];
        if (meta[0] != epoch || meta[1] != 1 || filled < 0 ||
            (mode == 5 ? filled != c : filled > offloaded) || cursor < 0 || cursor >= c) return;
    }
    if (!tid) {
        meta[5] = mode;
        meta[6] = c;
        meta[7] = offloaded;
    }
}

__simt_vf__ __launch_bounds__(LANES) inline void PreparePlan(
    __ubuf__ int *work, __gm__ const int *resident, __gm__ const int *hot,
    __gm__ const int *state, __gm__ const int *candidateCount,
    __gm__ const int *bitmap, __gm__ int *snap, __gm__ int *copyCount)
{
    // The short union and <=16K slots leave the candidate and previous
    // bitmap region unused throughout the later scratch reuse.
    int i = threadIdx.x;
    if (i < work[CONFIG + 8]) work[PREVIOUS + i] = L2Load(bitmap + i);
    for (int j = i; j < work[CONFIG + 8] * 8; j += LANES) work[CHOSEN + j] = 0;
    SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);
    asc_syncthreads();
    // All duplicates have the same protection bit. Resolve them before the
    // bit is available and keep the first occurrence. The low scratch words
    // are idle until the following AIV barrier and never alias the inputs.
    auto meta = work + METADATA;
    if (meta[5] == 5 && meta[4] > 0 && meta[4] <= 1024) {
        const int n = meta[4], c = meta[6];
        auto first = reinterpret_cast<__ubuf__ uint32_t *>(work);
        for (int j = i; j < c; j += LANES) first[j] = 1024;
        asc_syncthreads();
        for (int j = i; j < n; j += LANES) {
            int slot = work[CANDIDATES + j];
            if (slot >= 0 && slot < c) asc_atomic_min(first + slot, uint32_t(j));
        }
        asc_syncthreads();
        for (int j = i; j < n; j += LANES) {
            int slot = work[CANDIDATES + j];
            if (slot < 0 || slot >= c || first[slot] != uint32_t(j)) work[CANDIDATES + j] = -1;
        }
    }
    asc_syncthreads();
    // Clear the four route bitsets while other AIVs still merge TopK.
    // Allocate only copies raw IDs into [TEMP, TEMP+CAP) and protection
    // masks into STAGED_DST. Neither write may overwrite a bitset.
    const int words = (work[CONFIG + 3] + 31) / 32;
    for (int j = i; j < words; j += LANES) {
        work[TEMP + CAP + j] = work[TEMP + CAP + UNION_WORDS + j] = 0;
        work[CAP / 2 + j] = work[CAP / 2 + UNION_WORDS + j] = 0;
    }
    asc_threadfence();
}

// Copy-SFA dispatches the entire graph bucket and determines validity from
// TopK source IDs. Never publish stale queries on padding or a failed plan.
__simt_callee__ inline void ClearQueries(__gm__ int *src, __gm__ int *dst, __gm__ int *counts, int q)
{
    for (int i = threadIdx.x; i < q; i += LANES) L2Store(counts + i, 0);
    for (int i = threadIdx.x; i < q * TOPK; i += LANES) {
        L2Store(src + i, -1);
        L2Store(dst + i, -1);
    }
    asc_threadfence();
}

// work has UB_BYTES/4 words (216 KiB), with config at work + CONFIG.
// cfg[0..11] = {row, epoch, q, actual, first, kvBlock, nullBlock, hotBlocks, bitmapWords, scoreMask, hotFlag, prepared}.
// GM pointers PRE-OFFSET to a single request / pool row. topDst and topCounts start at first query.
// MTE2 has staged all Q rows at TEMP (ids) and STAGED_DST (hit masks).
__simt_vf__ __launch_bounds__(LANES) inline void Plan(
    __ubuf__ int *work, __gm__ const int *resident, __gm__ const int *hot,
    __gm__ const int *pool, __gm__ const int *state, __gm__ const int *candidates,
    __gm__ const int *candidateCount, __gm__ int *bitmap, __gm__ int *snap,
    __gm__ int *topDst, __gm__ int *topCounts,
    __gm__ int *copySrc, __gm__ int *copyDst, __gm__ int *copyCount, __gm__ int *topSrc)
{
    const int tid = threadIdx.x;
    auto cfg = work + CONFIG;
    const int q = cfg[2], a = cfg[3], first = cfg[4];
    const int kv = cfg[5], nullBlock = cfg[6], words = cfg[8];
    auto meta = work + METADATA;
    if (tid < q) work[ROUTE_LENGTHS + tid] = L2Load(topCounts + tid);
    if (!cfg[11]) SetupPlan(work, resident, hot, state, candidateCount, snap, copyCount);
    asc_syncthreads();
    const int mode = meta[5];
    if (mode < 0) return ClearQueries(topSrc, topDst, topCounts, q);
    const int c = meta[6], offloaded = meta[7];
    const int filled = first || !offloaded ? 0 : meta[2];
    const int cursor = first || !offloaded ? 0 : meta[3];
    int copies = 0;
    if (offloaded) {
        // The word following each hit mask records an invalid map entry.
        int pitch = (words + 8) & ~7;
        for (int i = tid; i <= words; i += LANES) {
            uint32_t hits = work[STAGED_DST + i];
            for (int route = 1; route < q; ++route) hits |= work[STAGED_DST + i + route * pitch];
            if (i == words || filled <= i * 32) {
                if (hits) asc_atomic_or(work + ERROR_FLAG, 1);
            } else {
                if (filled - i * 32 < 32 && (hits >> (filled & 31))) asc_atomic_or(work + ERROR_FLAG, 1);
                work[PROTECTED + i] = static_cast<int>(hits);
            }
        }
        const int wordsNeeded = (a + 31) / 32;
        int got = -1;
        int n = q > 1 && wordsNeeded <= UNION_WORDS
            ? IndexMisses(work, q, wordsNeeded, got)
            : Merge(work, q);
        if (work[ERROR_FLAG] || n > c) return ClearQueries(topSrc, topDst, topCounts, q);
        auto ids = work + CAP / 2;
        auto dst = ids + CAP;
        if (mode == 5) {
            if (got < 0) got = TakeCandidates(work, dst, n, c, candidates, meta[4]);
            if (Supplement(work, dst, n, got, c, cursor, bitmap) < n) return ClearQueries(topSrc, topDst, topCounts, q);
            copies = n;
            for (int i = tid; i < n; i += LANES) {
                L2Store(copySrc + i, ids[i]);
                L2Store(copyDst + i, dst[i]);
            }
        } else {
            int want = mode == 4 ? c : offloaded - filled;
            if (n > want) return ClearQueries(topSrc, topDst, topCounts, q);
            copies = Fill(work, mode, n, filled, a, kv, nullBlock, want, resident, pool, copySrc, copyDst);
            if (copies < 0) return ClearQueries(topSrc, topDst, topCounts, q);
        }
        auto rank = reinterpret_cast<__ubuf__ uint16_t *>(work);
        const int lanes = q == 1 ? LANES : q == 2 ? LANES / 2 : LANES / MAX_ROUTES;
        const int route = q == 1 ? 0 : q == 2 ? tid >> 8 : tid >> 7;
        if (route < q) {
            int count = work[ROUTE_LENGTHS + route];
            for (int i = tid & (lanes - 1); i < count; i += lanes) {
                int j = route * TOPK + i;
                auto bitmap = reinterpret_cast<__ubuf__ uint32_t *>(work + TEMP + CAP);
                int offset = cfg[11] && q > 1 && mode == 5
                    ? MaskRank(bitmap, work + TEMP + CAP + UNION_WORDS, work[TEMP + j])
                    : rank[j];
                L2Store(topDst + j, dst[offset]);
            }
        }
    }
    // Previous bitmap is no longer needed. Publish the current protection set
    // even on a zero-miss step, without mutating either map here.
    if (mode) {
        for (int i = tid; i < words; i += LANES) L2Store(bitmap + i, work[PROTECTED + i]);
    }
    if (!tid) {
        L2Store(copyCount, copies);
        // Only a valid, committed plan may advertise a usable score suffix.
        if (mode == 5 && cfg[10]) L2Store(snap + 6, cfg[9] | cfg[10]);
        L2Store(snap, mode);
    }
    asc_threadfence();
}
} // namespace qlih
