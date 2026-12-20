#pragma once

#include "kernel_operator.h"

namespace lim_incremental {
// A valid previous fill owns whole pages in a dense slot prefix. Only the
// first slot of each page is needed. The caller resets on removal or reuse.
__aicore__ inline bool CountCached(AscendC::GlobalTensor<uint32_t> bitmap,
                                   AscendC::GlobalTensor<int32_t> pool,
                                   uint32_t shift, uint32_t length, uint32_t actual,
                                   uint32_t &cached)
{
    const uint32_t page = 1U << shift;
    const uint32_t blocks = actual >> shift;
    uint32_t scanned = 0U;
    uint32_t high = 0U;
    cached = 0U;
    for (uint32_t word = 0U; word * 32U < blocks && scanned < length; ++word) {
        const uint32_t bits = bitmap.GetValue(word);
        if (!bits) continue;
        for (uint32_t bit = 0U; bit < 32U && scanned < length; ++bit) {
            const uint32_t block = word * 32U + bit;
            if (block >= blocks || ((bits >> bit) & 1U) == 0U) continue;
            scanned += page;
            const int32_t slot = pool.GetValue(block << shift);
            if (slot == INT32_MIN) continue;
            const uint32_t start = static_cast<uint32_t>(slot);
            if (start >= length || (start & (page - 1U)) != 0U) return false;
            cached += page;
            if (start + page > high) high = start + page;
        }
    }
    return scanned == length && high == cached;
}
} // namespace lim_incremental
