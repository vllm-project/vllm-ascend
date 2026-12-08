// SPDX-License-Identifier: Apache-2.0
#include "export.h"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <vector>

namespace {
struct Seen {
    uint32_t epoch;
    uint32_t slot;
    uint32_t source;
};

class Destinations {
public:
    bool Begin(size_t misses) {
        // At most half full. A generation tag keeps steady-state work
        // proportional to live misses, including when a prior plan was large.
        if (entries_.size() / 2 < misses) {
            size_t wanted = 16;
            while (wanted / 2 < misses) {
                if (wanted > entries_.max_size() / 2) return false;
                wanted *= 2;
            }
            entries_.resize(wanted);
        }
        if (++epoch_ == 0) {
            std::fill(entries_.begin(), entries_.end(), Seen{});
            epoch_ = 1;
        }
        return true;
    }

    // 0: new, 1: duplicate, 2: conflicting data for a single destination.
    unsigned Insert(uint32_t slot, uint32_t source) {
        const size_t mask = entries_.size() - 1;
        uint64_t hash = uint64_t(slot) * 0x9e3779b97f4a7c15ULL;
        size_t i = size_t(hash ^ (hash >> 32)) & mask;
        while (entries_[i].epoch == epoch_) {
            if (entries_[i].slot == slot) return entries_[i].source == source ? 1 : 2;
            i = (i + 1) & mask;
        }
        entries_[i] = {epoch_, slot, source};
        return 0;
    }

private:
    std::vector<Seen> entries_;
    uint32_t epoch_ = 0;
};

thread_local Destinations visited;
constexpr uintptr_t zeroRow = UINTPTR_MAX;

bool LayoutFits(uint64_t hostRows, uint64_t hotRows, uint32_t width, uint32_t page, uint64_t stride) {
    if (!width || !page || stride < uint64_t(page) * width) return false;
    if (hostRows > UINTPTR_MAX / width) return false;
    if (hotRows == 0) return true;
    const uint64_t last = hotRows - 1;
    const uint64_t lastEnd = (last % page + 1) * width;
    return lastEnd <= UINTPTR_MAX && last / page <= (UINTPTR_MAX - lastEnd) / stride;
}
}  // namespace

extern "C" uint64_t a5_plan_mailbox_bytes(uint32_t rows, uint32_t topk) {
    if (!rows || !topk || rows > INT32_MAX || topk > INT32_MAX) return 0;
    const uint64_t counts = (uint64_t(rows) + 15) / 16 * 16;
    const uint64_t pitch = (uint64_t(topk) + 15) / 16 * 16;
    const uint64_t plane = uint64_t(rows) * pitch;
    if (plane > (UINT64_MAX / sizeof(int32_t) - counts) / 2) return 0;
    return (counts + 2 * plane) * sizeof(int32_t);
}

extern "C" int a5_build_spans(const int32_t* words, uint32_t rows, uint32_t topk,
                             uint64_t host_rows, uint64_t hot_rows, uint32_t width,
                             uint32_t page, uint64_t stride, uintptr_t* src_offsets,
                             uintptr_t* dst_offsets, size_t* sizes, size_t capacity,
                             size_t* span_count) {
    if (!span_count) return 1;
    *span_count = 0;
    const uint64_t bytes = a5_plan_mailbox_bytes(rows, topk);
    if (!words || !bytes || bytes > SIZE_MAX || !LayoutFits(host_rows, hot_rows, width, page, stride) ||
        (capacity && (!src_offsets || !dst_offsets || !sizes))) return 1;
    const size_t pitch = (size_t(topk) + 15) / 16 * 16;
    const int32_t* source = words + (size_t(rows) + 15) / 16 * 16;
    const int32_t* destination = source + size_t(rows) * pitch;
    size_t misses = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const int32_t live = words[row];
        if (live < 0 || uint32_t(live) > topk) return 1;
        misses += size_t(live);
    }
    if (!misses) return 0;
    try {
        if (!visited.Begin(misses)) return 4;
    } catch (const std::bad_alloc&) {
        return 4;
    } catch (const std::length_error&) {
        return 4;
    }
    size_t emitted = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const size_t base = size_t(row) * pitch;
        for (int32_t col = 0; col < words[row]; ++col) {
            const int32_t s = source[base + col];
            const int32_t d = destination[base + col];
            if (s < 0 || d < 0 || uint32_t(d) >= hot_rows) continue;
            const uint32_t slot = uint32_t(d);
            const bool zero = uint32_t(s) >= host_rows;
            const unsigned seen = visited.Insert(slot, zero ? UINT32_MAX : uint32_t(s));
            if (seen == 2) return 3;
            if (seen == 1) continue;
            const uintptr_t src = zero ? zeroRow : uintptr_t(s) * width;
            const uintptr_t dst = (slot / page) * stride + uint64_t(slot % page) * width;
            if (emitted && !zero) {
                const size_t j = emitted - 1;
                if (src_offsets[j] != zeroRow && src_offsets[j] + sizes[j] == src &&
                    dst_offsets[j] + sizes[j] == dst) {
                    sizes[j] += width;
                    continue;
                }
            }
            if (emitted == capacity) return 2;
            src_offsets[emitted] = src;
            dst_offsets[emitted] = dst;
            sizes[emitted++] = width;
        }
    }
    *span_count = emitted;
    return 0;
}
