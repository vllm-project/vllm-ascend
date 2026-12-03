/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MIXED_MOE_MX_SCALE_WINDOW_H
#define MIXED_MOE_MX_SCALE_WINDOW_H

#include <cstdint>

#ifdef __aicore__
#define MIXED_MX_INLINE __aicore__ inline
#else
#define MIXED_MX_INLINE inline
#endif

// Pure layout/selection rules shared by Host validation and the four AICs.
// AIV continues using two 256 KiB data slots. Each slot's fixed high region
// belongs to one scale buffer, independently of the current data buffer id.
namespace MixedMxScale {
constexpr uint64_t kL1SlotBytes = 256 * 1024;
constexpr uint64_t kGroupSize = 32;

template <class Tiling>
MIXED_MX_INLINE uint64_t DataPrefixEnd(const Tiling& t, bool has_b_scale)
{
    const uint64_t norm_element_bytes = has_b_scale ? 0 : sizeof(uint64_t);
    const uint64_t small = (t.small_m_limit + t.narrow_nbs) * t.small_aic_kbs +
                           t.narrow_nbs * norm_element_bytes;
    const uint64_t wide = (t.wide_m_limit + t.wide_nbs) * t.middle_aic_kbs +
                          t.wide_nbs * norm_element_bytes;
    uint64_t end = small > wide ? small : wide;
    if (t.n_only_mode != 0) {
        const uint64_t middle = (256 + t.narrow_nbs) * t.middle_aic_kbs +
                                t.narrow_nbs * norm_element_bytes;
        if (middle > end) end = middle;
    }
    return end;
}

MIXED_MX_INLINE uint64_t SelectK(uint64_t total_k, uint64_t data_k,
                               uint64_t aligned_m, uint64_t n,
                               uint64_t data_prefix_end, bool has_b_scale)
{
    if (data_prefix_end >= kL1SlotBytes) return 0;
    const uint64_t rows = aligned_m + (has_b_scale ? n : 0);
    const uint64_t capacity = kL1SlotBytes - data_prefix_end;
    for (uint64_t candidate = 4096; candidate >= 64; candidate >>= 1) {
        const uint64_t window_k = total_k < candidate ? total_k : candidate;
        // An interior window boundary must coincide with a data-K boundary.
        // A total-K-sized final window may be shorter than one data block.
        if (window_k < total_k && window_k % data_k != 0) continue;
        if (rows * window_k / kGroupSize <= capacity) return window_k;
    }
    return 0;
}

struct Window {
    uint64_t begin;
    uint64_t extent;
    uint64_t slot;
};

MIXED_MX_INLINE Window GetWindow(uint64_t total_k, uint64_t scale_k, uint64_t k_offset)
{
    // Host validates SelectK != 0 for all supported tile capacities.
    const uint64_t index = k_offset / scale_k;
    const uint64_t begin = index * scale_k;
    const uint64_t remaining = total_k - begin;
    return {begin, remaining < scale_k ? remaining : scale_k, index & 1};
}

MIXED_MX_INLINE bool IsLastBlock(const Window& w, uint64_t k_offset, uint64_t block_k)
{
    return k_offset + block_k == w.begin + w.extent;
}
} // namespace MixedMxScale

#undef MIXED_MX_INLINE
#endif
