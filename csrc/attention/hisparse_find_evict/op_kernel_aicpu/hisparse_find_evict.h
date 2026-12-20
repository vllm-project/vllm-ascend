#ifndef HISPARSE_FIND_EVICT_H_
#define HISPARSE_FIND_EVICT_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace hisparse::fe {

constexpr int kPlan = 32768;
constexpr int kCandidates = 1024;
constexpr int kWindow = 4096;
constexpr int kSamples = 256;
constexpr int kRoutes = 4;
constexpr int kHotKeyFlag = 1 << 4;
constexpr int kHotKeyOffset = 24576;  // int32 words in a request's destination plan
constexpr int kHotKeyLimit = 16384;   // uint16 keys, indexed by local slot
static_assert(kHotKeyOffset >= kRoutes * 2048);
static_assert((kPlan - kHotKeyOffset) * sizeof(int32_t) == kHotKeyLimit * sizeof(uint16_t));
constexpr int kSnapshotWidth = 8;
constexpr int kStateWidth = 4;
constexpr int kCursorStep = 4099;
constexpr int32_t kNotCached = INT32_MIN;
constexpr int32_t kEmpty = -1;
enum Mode { kClear = 1, kFill = 2, kAppend = 3, kRebuild = 4, kSteady = 5 };
enum Stage { kFull = 0, kCommitOnly = 1, kCommitAndSample = 2 };

// All strides are in elements. Plans and scores follow batch order, while the
// persistent arrays, including the current protection bits, follow Pool order.
struct Batch {
    int rows;
    int poolRows;
    int pitch;
    int depth;
    int stage;
    const int32_t *snapshot;
    const uint16_t *scores;
    const int32_t *used;
    const int32_t *src;
    const int32_t *dst;
    const int32_t *counts;
    int32_t *forward;
    int32_t *reverse;
    int32_t *state;
    int32_t *candidates;
    int32_t *candidateCounts;
};

struct Snapshot {
    int mode, row, epoch, q, length, capacity, mask, offloaded;

    explicit Snapshot(const int32_t *s)
        : mode(s[0]), row(s[1]), epoch(s[2]), q(s[3]), length(s[4]), capacity(s[5]), mask(s[6]), offloaded(s[7])
    {}

    bool Reset() const { return mode == kClear || mode == kFill || mode == kRebuild; }
    bool HasAllScores() const { return (mask & ~kHotKeyFlag) == (1 << q) - 1; }
    bool UseHotKeys(int stage) const
    {
        return stage == kFull && mode == kSteady && capacity <= kHotKeyLimit &&
               (mask & kHotKeyFlag) && HasAllScores();
    }
};

struct Row {
    const int32_t *src;
    const int32_t *dst;
    int count;
    const int32_t *used;
    int32_t *forward;
    int32_t *reverse;
    int32_t *state;

    Row(const Batch &batch, size_t b, size_t row)
        : src(batch.src + b * kPlan), dst(batch.dst + b * kPlan), count(batch.counts[b]),
          used(batch.used + row * (batch.depth / 32)), forward(batch.forward + row * batch.pitch),
          reverse(batch.reverse + row * batch.depth), state(batch.state + row * kStateWidth)
    {}
};

// A rebuild concatenates the sorted TopK union with sorted fillers. Validate
// both runs and their intersection without a full source-sized scratch table.
inline bool ValidFill(const Snapshot &s, const Row &r)
{
    const int begin = s.mode == kAppend ? r.state[2] : 0;
    if (begin < 0 || begin > s.offloaded || r.count != std::min(s.capacity, s.offloaded) - begin) {
        return false;
    }
    int split = r.count;
    for (int i = 0; i < r.count; ++i) {
        const int src = r.src[i];
        if (src < 0 || src >= s.length || r.dst[i] != begin + i) {
            return false;
        }
        if (s.mode == kAppend && (r.reverse[begin + i] != kEmpty || r.forward[src] != kNotCached)) {
            return false;
        }
        if (i > 0 && src <= r.src[i - 1]) {
            if (s.mode != kRebuild || split != r.count || src == r.src[i - 1]) {
                return false;
            }
            split = i;
        }
    }
    for (int i = 0, j = split; i < split && j < r.count;) {
        if (r.src[i] == r.src[j]) {
            return false;
        }
        if (r.src[i] < r.src[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return true;
}

inline bool ValidReplacements(const Snapshot &s, const Row &r)
{
    if (r.count == 0) {
        return true;
    }
    // Consuming a bit checks both protection and uniqueness.
    uint32_t allowed[kPlan / 32];
    __builtin_memcpy(allowed, r.used, ((s.capacity + 31) / 32) * sizeof(uint32_t));
    int previous = -1;
    int mismatch = 0;
    // Check address bounds before issuing hints. Overlap both sparse forward
    // lookups with the next block's validation, without modifying either map.
    constexpr int block = 32;
    for (int base = 0; base < r.count + block; base += block) {
        for (int i = base; i < std::min(r.count, base + block); ++i) {
            const int src = r.src[i], dst = r.dst[i];
            if (src <= previous || src >= s.length ||
                static_cast<unsigned>(dst) >= static_cast<unsigned>(s.capacity)) {
                return false;
            }
            previous = src;
            __builtin_prefetch(r.forward + src, 1, 3);
            const uint32_t bit = 1U << (dst % 32);
            const int old = r.reverse[dst];
            if (!(allowed[dst / 32] & bit) ||
                static_cast<unsigned>(old) >= static_cast<unsigned>(s.length)) {
                return false;
            }
            allowed[dst / 32] ^= bit;
            __builtin_prefetch(r.forward + old, 1, 3);
        }
        for (int i = std::max(0, base - block); i < std::min(r.count, base); ++i) {
            const int dst = r.dst[i];
            mismatch |= (r.forward[r.reverse[dst]] ^ dst) | (r.forward[r.src[i]] ^ kNotCached);
        }
    }
    return mismatch == 0;
}

inline bool ValidPlan(const Snapshot &s, const Row &r, const Batch &batch)
{
    if (s.epoch < 0 || s.q < 1 || s.q > kRoutes || s.length < s.q || s.length > batch.pitch ||
        s.capacity < 0 || s.capacity > batch.depth || s.offloaded < 0 || s.offloaded > s.length ||
        r.count < 0 || r.count > s.capacity) {
        return false;
    }
    if (s.mode == kClear) {
        return s.offloaded == 0 && r.count == 0;
    }
    if (s.capacity == 0 || s.offloaded == 0) {
        return false;
    }
    if (!s.Reset() && (r.state[0] != s.epoch || r.state[1] != 1 ||
                       r.state[3] < 0 || r.state[3] >= s.capacity)) {
        return false;
    }
    switch (s.mode) {
        case kFill:
        case kAppend:
            return s.offloaded < s.capacity && ValidFill(s, r);
        case kRebuild:
            return s.offloaded >= s.capacity && ValidFill(s, r);
        case kSteady:
            // Check sparse mappings only after the read-only window scan.
            return s.offloaded >= s.capacity && r.state[2] == s.capacity && r.count <= s.q * 2048;
        default:
            return false;
    }
}

// No allocations, no speculative deletion of candidates. A steady step only
// touches the mappings in the actual union-miss plan.
inline void Commit(const Snapshot &s, const Row &r, const Batch &batch)
{
    if (s.Reset()) {
        std::fill_n(r.forward, batch.pitch, kNotCached);
        std::fill_n(r.reverse, batch.depth, kEmpty);
    }
    if (s.mode == kSteady) {
        // Validated replacements are disjoint. Write the hottest lines first.
        for (int i = r.count - 1; i >= 0; --i) {
            const int dst = r.dst[i], src = r.src[i];
            r.forward[r.reverse[dst]] = kNotCached;
            r.forward[src] = dst;
            r.reverse[dst] = src;
        }
        return;
    }
    for (int i = 0; i < r.count; ++i) {
        const int dst = r.dst[i], src = r.src[i];
        r.forward[src] = dst;
        r.reverse[dst] = src;
    }
}

struct Window {
    // Only local slot indices are narrowed. Source IDs remain int32 throughout.
    // The bitmap path stores eight lanes at a time; only the valid prefix is used.
    uint16_t slots[kWindow + 8];
    int width = 0;

    bool Collect(int begin, int end, const int32_t *used, const int32_t *reverse, int length)
    {
        for (int base = begin & ~31; base < end && width < kWindow; base += 32) {
            if (base + 144 < end) {
                __builtin_prefetch(reverse + base + 128, 0, 3);
                __builtin_prefetch(reverse + base + 144, 0, 3);
            }
            uint32_t available = ~static_cast<uint32_t>(used[base / 32]);
            if (base < begin) {
                available &= UINT32_MAX << (begin - base);
            }
            if (base + 32 > end) {
                available &= UINT32_MAX >> (base + 32 - end);
            }
            while (available && width < kWindow) {
                const int slot = base + __builtin_ctz(available);
                available &= available - 1;
                const int src = reverse[slot];
                if (static_cast<uint32_t>(src) >= static_cast<uint32_t>(length)) {
                    if (src == kEmpty) {
                        continue;
                    }
                    return false;
                }
                slots[width++] = static_cast<uint16_t>(slot);
            }
        }
        return true;
    }
};

template<int Q>
inline uint16_t ReadScore(const uint16_t *scores, int pitch, int length, int src)
{
    // Last route sees every source in [0, A). Earlier routes must not use
    // scores left in the causal tail or an inactive fourth route.
    if constexpr (Q == 1) {
        return scores[src];
    }
    if (__builtin_expect(src <= length - Q, 1)) {
        const auto first = std::min(scores[src], scores[pitch + src]);
        if constexpr (Q == 2) {
            return first;
        } else if constexpr (Q == 3) {
            return std::min(first, scores[2 * pitch + src]);
        } else {
            return std::min(first, std::min(scores[2 * pitch + src], scores[3 * pitch + src]));
        }
    }
    uint16_t key = scores[(Q - 1) * pitch + src];
    for (int lane = 0; lane < Q - 1; ++lane) {
        if (src < length - Q + lane + 1) {
            key = std::min(key, scores[lane * pitch + src]);
        }
    }
    return key;
}

// Queue independent source IDs a few dozen slots ahead. Keep the ring small
// even for four widely separated score rows. Only the last Q-1 source IDs
// need a causal mask. Negative IDs encode already sampled keys on the rescan.
template<int Q, bool Sampling, class Consume>
inline void Gather(const Window &w, const Row &r, const uint16_t *scores, int pitch, int length,
                   std::array<uint16_t, kSamples> &sample, Consume consume)
{
    constexpr int ahead = Q == 1 ? 64 : 32;
    const int n = Sampling ? kSamples : w.width;
    int ids[ahead];
    int sampled = 0, next = 0;
    auto issue = [&](int i) {
        if constexpr (Sampling) {
            i = i * w.width / kSamples;
        } else if (i == next) {
            next = ++sampled * w.width / kSamples;
            return -sampled;
        }
        const int src = r.reverse[w.slots[i]];
        if (Q == 1 || src <= length - Q) {
            for (int lane = 0; lane < Q; ++lane) {
                __builtin_prefetch(scores + lane * pitch + src, 0, 3);
            }
        }
        return src;
    };
    for (int i = 0; i < ahead; ++i) {
        ids[i] = issue(i);
    }
    for (int i = 0; i < n; ++i) {
        const int src = ids[i % ahead];
        if (i + ahead < n) {
            ids[i % ahead] = issue(i + ahead);
        }
        const auto key = !Sampling && src < 0 ? sample[-1 - src] : ReadScore<Q>(scores, pitch, length, src);
        if (consume(i, key)) {
            break;
        }
    }
}

// Both score sources use the same sample rank and stable low/tie ordering.
template<class Scan>
inline int FilterWindow(Window &w, std::array<uint16_t, kSamples> &order, int stage,
                        int32_t *out, Scan scan)
{
    const int rank = (kCandidates * kSamples - 1) / w.width;
    std::nth_element(order.begin(), order.begin() + rank, order.end());
    const uint16_t threshold = order[rank];
    if (stage == kCommitAndSample) {
        // The diagnostic stage must actually read and rank its sample.
        volatile uint16_t sampledThreshold = threshold;
        (void)sampledThreshold;
        return 0;
    }

    // Compact strict lows into the already consumed window prefix (low <= i).
    // The extra tie entry absorbs discarded writes after the tie list is full.
    uint16_t ties[kCandidates + 1];
    int low = 0, equal = 0;
    scan([&](int i, uint16_t key) {
        const auto slot = w.slots[i];
        w.slots[low] = slot;
        ties[equal] = slot;
        low += key < threshold;
        equal += (key == threshold) & (equal < kCandidates);
        return low == kCandidates;
    });
    const int take = std::min(kCandidates - low, equal);
    std::copy_n(w.slots, low, out);
    std::copy_n(ties, take, out + low);
    return low + take;
}

template<int Q>
inline int Filter(Window &w, const Row &r, const uint16_t *scores, const Batch &batch,
                  int length, int32_t *out)
{
    std::array<uint16_t, kSamples> sample;
    Gather<Q, true>(w, r, scores, batch.pitch, length, sample, [&](int i, uint16_t key) {
        sample[i] = key;
        return false;
    });
    auto order = sample;
    return FilterWindow(w, order, batch.stage, out, [&](auto consume) {
        Gather<Q, false>(w, r, scores, batch.pitch, length, sample, consume);
    });
}

inline int FilterHot(Window &w, const uint16_t *hot, int32_t *out)
{
    std::array<uint16_t, kSamples> order;
    for (int j = 0; j < kSamples; ++j) {
        order[j] = hot[w.slots[j * w.width / kSamples]];
    }
    return FilterWindow(w, order, kFull, out, [&](auto consume) {
        for (int i = 0; i < w.width; ++i) {
            if (consume(i, hot[w.slots[i]])) {
                break;
            }
        }
    });
}

inline int Select(const Snapshot &s, const Row &r, Window &window, const Batch &batch,
                  size_t b, int32_t *out)
{
    if (window.width <= kCandidates) {
        if (batch.stage != kFull) {
            return 0;
        }
        std::copy_n(window.slots, window.width, out);
        return window.width;
    }
    if (s.UseHotKeys(batch.stage)) {
        // QLIH supplies causal minima for unprotected slots only. Replacements
        // are protected, so the selected slots still refer to the same sources.
        return FilterHot(window, reinterpret_cast<const uint16_t *>(r.dst + kHotKeyOffset), out);
    }
    const auto *scores = batch.scores + b * kRoutes * batch.pitch;
    switch (s.q) {
        case 1: return Filter<1>(window, r, scores, batch, s.length, out);
        case 2: return Filter<2>(window, r, scores, batch, s.length, out);
        case 3: return Filter<3>(window, r, scores, batch, s.length, out);
        default: return Filter<4>(window, r, scores, batch, s.length, out);
    }
}

// Increasing set-bit offsets for each possible byte of the eligibility bitmap.
// The next store overwrites the unused suffix of the current eight-lane store.
struct ExpandTable {
    uint16_t positions[256][8]{};
    uint8_t count[256]{};
    constexpr ExpandTable()
    {
        for (int mask = 0; mask < 256; ++mask) {
            for (int j = 0; j < 8; ++j) {
                if (mask & (1 << j)) positions[mask][count[mask]++] = static_cast<uint16_t>(j);
            }
        }
    }
};
inline constexpr ExpandTable kExpand{};

struct HotGroups {
    struct Word {
        uint32_t bits;
        uint16_t base;
    };
    Word words[kHotKeyLimit / 32 + 1];  // the cursor word can occur twice
    uint16_t *const slots;
    int size = 0;
    int width = 0;

    // Share only the slot scratch. The scalar fallback must still start at rank 0.
    explicit HotGroups(Window &window) : slots(window.slots) {}

    int Append(uint32_t mask, int base, int n)
    {
        using IDs = uint16_t __attribute__((vector_size(16)));
        for (int j = 0; j < 32; j += 8) {
            const uint32_t x = (mask >> j) & 255;
            IDs ids;
            __builtin_memcpy(&ids, kExpand.positions[x], sizeof(ids));
            ids += static_cast<uint16_t>(base + j);
            __builtin_memcpy(slots + n, &ids, sizeof(ids));
            n += kExpand.count[x];
        }
        return n;
    }

    // An empty or invalid source anywhere in a loaded word requests scalar
    // revalidation, which checks only the exact eligible prefix before commit.
    bool Collect(int begin, int end, const Row &r, int length, const uint16_t *hot)
    {
        using Ids = uint32_t __attribute__((vector_size(16)));
        Ids highest{};
        for (int base = begin & ~31; base < end && width < kWindow; base += 32) {
            uint32_t mask = ~static_cast<uint32_t>(r.used[base / 32]);
            if (base < begin) mask &= UINT32_MAX << (begin - base);
            if (base + 32 > end) mask &= UINT32_MAX >> (base + 32 - end);
            if (!mask) continue;
            if (base + 144 < end) {
                __builtin_prefetch(r.reverse + base + 128, 0, 3);
                __builtin_prefetch(r.reverse + base + 144, 0, 3);
            }
            __builtin_prefetch(hot + base, 0, 3);
            for (int j = 0; j < 32; j += 4) {
                Ids src;
                __builtin_memcpy(&src, r.reverse + base + j, sizeof(src));
                highest = src > highest ? src : highest;
            }
            if (width > kWindow - 32 && width + __builtin_popcount(mask) > kWindow) {
                uint32_t rest = mask;
                for (int i = width; i < kWindow; ++i) rest &= rest - 1;
                mask ^= rest;
            }
            width = Append(mask, base, width);
            words[size++] = {mask, static_cast<uint16_t>(base)};
        }
        const auto maximum = std::max(std::max(highest[0], highest[1]), std::max(highest[2], highest[3]));
        return maximum < static_cast<uint32_t>(length);
    }

    // The low byte encodes strict lows, the high byte encodes ties.
    static inline uint32_t Compare8(const uint16_t *p, uint16_t threshold)
    {
#if defined(__aarch64__) && defined(__ARM_NEON)
        using Keys = uint16x8_t;
#else
        using Keys = uint16_t __attribute__((vector_size(16)));
#endif
        constexpr Keys bits{1, 2, 4, 8, 16, 32, 64, 128};
        Keys keys;
        __builtin_memcpy(&keys, p, sizeof(keys));
        const Keys low = (Keys)(keys < threshold);
        const Keys tie = (Keys)(keys == threshold);
        const Keys tagged = (low & bits) | (tie & (bits << 8));
#if defined(__aarch64__) && defined(__ARM_NEON)
        return vaddvq_u16(tagged);
#else
        return tagged[0] + tagged[1] + tagged[2] + tagged[3] + tagged[4] + tagged[5] + tagged[6] + tagged[7];
#endif
    }

    // Two byte histograms select exactly the same unsigned 16-bit order statistic.
    uint16_t SampleThreshold(const uint16_t *hot) const
    {
        std::array<uint16_t, kSamples> order;
        uint16_t high[256]{}, low[256]{};
        for (int j = 0; j < kSamples; ++j) {
            const auto key = hot[slots[j * width / kSamples]];
            order[j] = key;
            ++high[key >> 8];
        }
        int rank = (kCandidates * kSamples - 1) / width;
        int hi = 0, lo = 0;
        while (rank >= high[hi]) rank -= high[hi++];
        for (const auto key : order) low[key & 255] += (key >> 8) == hi;
        while (rank >= low[lo]) rank -= low[lo++];
        return static_cast<uint16_t>((hi << 8) + lo);
    }

    int Select(const uint16_t *hot, int32_t *out)
    {
        if (width <= kCandidates) {
            std::copy_n(slots, width, out);
            return width;
        }
        const auto threshold = SampleThreshold(hot);
        int n = 0;
        // The whole final word can overshoot K by at most 31. Clamp before
        // publishing so that the caller's unused tail remains untouched.
        for (int i = 0; i < size && n < kCandidates; ++i) {
            Word &w = words[i];
            const auto *p = hot + w.base;
            const uint32_t a = Compare8(p, threshold), b = Compare8(p + 8, threshold);
            const uint32_t c = Compare8(p + 16, threshold), d = Compare8(p + 24, threshold);
            const uint32_t low = (a & 255U) | ((b & 255U) << 8) | ((c & 255U) << 16) | (d << 24);
            const uint32_t tie = (a >> 8) | (b & 0xff00U) | ((c & 0xff00U) << 8) | ((d & 0xff00U) << 16);
            n = Append(w.bits & low, w.base, n);
            w.bits &= tie;
        }
        for (int i = 0; i < size && n < kCandidates; ++i) {
            auto m = words[i].bits;
            while (m && n < kCandidates) {
                slots[n++] = static_cast<uint16_t>(words[i].base + __builtin_ctz(m));
                m &= m - 1;
            }
        }
        n = std::min(n, kCandidates);
        std::copy_n(slots, n, out);
        return n;
    }
};

// No two workers may touch one Pool row. The first occurrence of a duplicate
// marks it invalid, the others do not write anything. Skip snapshots may alias.
inline void ProcessRow(const Batch &batch, size_t b)
{
    const Snapshot s(batch.snapshot + b * kSnapshotWidth);
    if (s.mode <= 0 || s.row < 0 || s.row >= batch.poolRows) {
        return;
    }
    bool duplicate = false;
    for (size_t i = 0; i < static_cast<size_t>(batch.rows); ++i) {
        const auto *other = batch.snapshot + i * kSnapshotWidth;
        if (i != b && other[0] > 0 && other[1] == s.row) {
            if (i < b) {
                return;
            }
            duplicate = true;
            break;
        }
    }
    const Row r(batch, b, s.row);
    int32_t &count = batch.candidateCounts[s.row];
    count = 0;
    if (duplicate || !ValidPlan(s, r, batch)) {
        r.state[1] = -1;
        return;
    }

    const int start = s.Reset() ? 0 : r.state[3];
    Window window;
    HotGroups grouped(window);
    const uint16_t *hot = nullptr;
    if (s.UseHotKeys(batch.stage) && s.capacity % 32 == 0) {
        const auto *keys = reinterpret_cast<const uint16_t *>(r.dst + kHotKeyOffset);
        if (grouped.Collect(start, s.capacity, r, s.length, keys) &&
            grouped.Collect(0, start, r, s.length, keys)) hot = keys;
    }
    if (!hot && batch.stage != kCommitOnly && (s.mode == kSteady || s.mode == kRebuild) && s.HasAllScores()) {
        // Validate the eligible window before modifying either map. On rebuild,
        // src[slot] is the complete new reverse table. On steady steps every
        // changed destination is protected, so eligible sources never change.
        const int32_t *reverse = s.mode == kRebuild ? r.src : r.reverse;
        if (!window.Collect(start, s.capacity, r.used, reverse, s.length) ||
            !window.Collect(0, start, r.used, reverse, s.length)) {
            r.state[1] = -1;
            return;
        }
    }

    if (s.mode == kSteady && !ValidReplacements(s, r)) {
        r.state[1] = -1;
        return;
    }
    Commit(s, r, batch);
    int32_t *out = batch.candidates + static_cast<size_t>(s.row) * kCandidates;
    if (hot) {
        count = grouped.Select(hot, out);
    } else if (window.width > 0) {
        count = Select(s, r, window, batch, b, out);
    }
    r.state[0] = s.epoch;
    r.state[2] = std::min(s.offloaded, s.capacity);
    r.state[3] = s.capacity > 0 ? (start + kCursorStep) % s.capacity : 0;
    r.state[1] = 1;
}

}  // namespace hisparse::fe
#endif
