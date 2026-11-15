// SPDX-License-Identifier: Apache-2.0
#ifndef MIXED_W2_W4_ROUTED_ROW_BOUNDS_H
#define MIXED_W2_W4_ROUTED_ROW_BOUNDS_H

#include <cstdint>

namespace MixedW2W4GroupedMatmulSwigluQuantDownWeightNz {
// Validate on device before any component computes a pointer from the counts.
// Subtraction avoids signed/unsigned overflow even for corrupted route counts.
template <typename Counts>
__aicore__ inline bool CheckRoutedRowBounds(Counts& counts, uint64_t expertCount,
                                          uint64_t capacity, uint64_t& liveRows)
{
    liveRows = 0;
    for (uint64_t expert = 0; expert < expertCount; ++expert) {
        const int64_t count = counts.GetValue(expert);
        if (count < 0 || static_cast<uint64_t>(count) > capacity - liveRows) {
            return false;
        }
        liveRows += static_cast<uint64_t>(count);
    }
    return true;
}
} // namespace MixedW2W4GroupedMatmulSwigluQuantDownWeightNz
#endif
