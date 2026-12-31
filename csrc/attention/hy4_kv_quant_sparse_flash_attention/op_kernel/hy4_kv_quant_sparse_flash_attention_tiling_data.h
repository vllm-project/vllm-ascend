// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace qsfa_a5_bsnd {
constexpr int MaxQueryRows = 64 * 1024;
constexpr int MaxDecodeBatch = 768;
// Compact callers may flatten [B, S1] to [B * S1, 1].
constexpr int MaxDecodeRows = MaxDecodeBatch * MaxQueryRows;
// The paged history's extra candidate slots are independent of S1.
constexpr int MaxPagedIndexWidth = 2068;
constexpr int RawCacheBytes = 1000;
constexpr int MaxTablePages = 16384;
constexpr int PageUnit = 64;
constexpr int MaxPageSize = 4096;
}  // namespace qsfa_a5_bsnd

struct Hy4QsfaTilingData {
    int32_t batch;
    int32_t queryRows;
    int32_t kvRows;
    float scale;
    int32_t rowBytes;
    int32_t queryHeads;
    int32_t physicalPages;
    int32_t tableColumns;
    uint32_t pageSize;
    uint32_t pageMultiplier;
    int32_t indexWidth;
};
