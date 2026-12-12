// SPDX-License-Identifier: LicenseRef-CANN-Open-Software-License-Agreement-2.0
#pragma once
#include <stdint.h>

namespace qsfa_a5_bsnd {
// Shared by host workspace sizing and the device cache selection.
#if defined(__CCE_AICORE__)
__aicore__
#endif
    inline bool
    UseSharedDecodedKv(bool fullStaticSingleBatch, uint32_t queryLength, uint32_t kvLength) {
    constexpr uint32_t maxCacheRows = 524288;
    constexpr uint32_t topK = 2048;
    constexpr uint32_t minReadsPerRow = 8;
    return fullStaticSingleBatch && kvLength <= maxCacheRows &&
           static_cast<uint64_t>(queryLength) * topK >= static_cast<uint64_t>(kvLength) * minReadsPerRow;
}
} // namespace qsfa_a5_bsnd
