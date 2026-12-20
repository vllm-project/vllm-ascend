// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#pragma once

#include <algorithm>
#include <cstdint>

namespace hisparse_plan {
constexpr int32_t kBlockSize = 128;
constexpr int32_t kNullBlock = 0;
constexpr int64_t kMaxHotPages = 32640 / kBlockSize;

struct Table {
    const int32_t *data;
    int64_t width;
    int64_t stride;
};

struct Batch {
    int64_t rows;
    int64_t capacity;
    int64_t tokenRows;
    int64_t width;
    int32_t pageStride;
    const int32_t *starts;
    const int32_t *requestIds;
    const int32_t *lengths;
    const int32_t *states;
    Table source;
    Table resident;
    Table hot;
    int32_t *lastHot;
    int32_t *lastPages;
    int32_t *lastSeq;
    int32_t *tables;
    int32_t *valid;
    int32_t *entries;
    int32_t *ends;
    int32_t *seq;
    int32_t *first;
    int32_t *bulk;
};

// AICPU writes directly into the persistent group buffers. All indices are
// in blocks. A strided C8 view already accounts for its physical page pitch.
inline void CopyRow(int32_t *dst, int64_t width, const Table &input, int64_t row, int32_t scale)
{
    const auto *src = input.data + row * input.stride;
    if (scale == 1) {
        std::copy_n(src, input.width, dst);
    } else {
        for (int64_t i = 0; i < input.width; ++i) {
            dst[i] = static_cast<int32_t>(static_cast<uint32_t>(src[i]) * static_cast<uint32_t>(scale));
        }
    }
    std::fill(dst + input.width, dst + width, kNullBlock);
}

inline bool Prepare(const Batch &b)
{
    const int64_t plane = b.capacity * b.width;
    const int32_t tokens = b.starts[b.rows];
    const int64_t budget = std::min(b.hot.width, kMaxHotPages);
    int32_t valid = 0;
    for (int64_t i = 0; i < b.rows; ++i) {
        const int32_t begin = b.starts[i];
        if (begin < 0 || begin > b.starts[i + 1] || b.lengths[i] < 0) {
            return false;
        }
        const bool active = begin < tokens;
        const int64_t token = std::min<int64_t>(begin, b.tokenRows - 1);
        const int32_t req = std::max(b.requestIds[token], 0);
        if (req >= b.capacity || b.states[req] >= b.capacity) {
            return false;
        }
        const int32_t state = b.states[req];
        const bool bound = active && state >= 0;
        valid += bound;
        const int32_t row = std::max(state, 0);
        auto *source = b.tables + i * b.width;
        auto *resident = source + plane;
        auto *hot = resident + plane;
        const int64_t pages = (static_cast<int64_t>(b.lengths[i]) + kBlockSize - 1) / kBlockSize;
        const int64_t limit = std::min(pages, b.resident.width);
        const auto *src = b.resident.data + row * b.resident.stride;
        int32_t misses = 0;
        for (int64_t j = 0; j < limit; ++j) {
            misses += src[j] == kNullBlock;
        }
        if (bound) {
            CopyRow(source, b.width, b.source, i, 1);
            CopyRow(resident, b.width, b.resident, row, b.pageStride);
        } else {
            std::fill_n(source, b.width, kNullBlock);
            std::fill_n(resident, b.width, kNullBlock);
        }
        if (bound && misses > 0) {
            CopyRow(hot, b.width, b.hot, i, b.pageStride);
            std::fill(hot + budget, hot + b.hot.width, kNullBlock);
        } else {
            std::fill_n(hot, b.width, kNullBlock);
        }

        const bool reset = bound && (b.lastPages[row] < 0 ||
            !std::equal(hot, hot + budget, b.lastHot + row * b.hot.width) || b.lastSeq[row] > b.lengths[i] ||
            b.lastPages[row] > misses || (b.lastPages[row] < budget && misses >= budget));
        b.first[i] = reset;
        b.bulk[i] = reset || (bound && misses > 0 && misses < budget);
        b.entries[i] = bound ? row : static_cast<int32_t>(b.capacity);
        b.seq[i] = b.lengths[i];
        // Use the unpublished output for scratch so this task needs no heap.
        b.ends[i] = misses;
    }

    // Read all old histories before scattering. Absent rows must reset even
    // if they return with the same hot pages. Padding shares one sink.
    std::fill_n(b.lastPages, b.capacity + 1, -1);
    for (int64_t i = 0; i < b.rows; ++i) {
        const int32_t entry = b.entries[i];
        std::copy_n(b.tables + 2 * plane + i * b.width, b.hot.width, b.lastHot + entry * b.hot.width);
        b.lastPages[entry] = b.ends[i];
        b.lastSeq[entry] = b.seq[i];
        b.ends[i] = b.starts[std::min<int64_t>(i + 1, valid)];
    }
    *b.valid = valid;
    return true;
}
}  // namespace hisparse_plan
