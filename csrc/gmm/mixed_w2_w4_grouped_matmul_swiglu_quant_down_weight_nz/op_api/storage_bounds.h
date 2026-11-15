// SPDX-License-Identifier: Apache-2.0
#ifndef MIXED_W2_W4_STORAGE_BOUNDS_H
#define MIXED_W2_W4_STORAGE_BOUNDS_H

#include <cstddef>
#include <cstdint>
#include <limits>

namespace gmm {
// Counts are in elements of the descriptor dtype. A zero-sized view accesses
// no elements but its offset must still be inside (or just past) the storage.
inline bool CheckViewStorageBounds(const int64_t* dims, const int64_t* strides, size_t rank,
                                   int64_t offset, uint64_t storageElements)
{
    if (offset < 0 || static_cast<uint64_t>(offset) > storageElements) {
        return false;
    }
    bool empty = false;
    for (size_t index = 0; index < rank; ++index) {
        if (dims[index] < 0 || strides[index] < 0) {
            return false;
        }
        empty = empty || dims[index] == 0;
    }
    if (empty) {
        return true;
    }
    uint64_t last = static_cast<uint64_t>(offset);
    for (size_t index = 0; index < rank; ++index) {
        const uint64_t distance = static_cast<uint64_t>(dims[index] - 1);
        const uint64_t stride = static_cast<uint64_t>(strides[index]);
        if (stride != 0 && distance > (std::numeric_limits<uint64_t>::max() - last) / stride) {
            return false;
        }
        last += distance * stride;
    }
    return last < storageElements;
}
} // namespace gmm
#endif
