// SPDX-License-Identifier: Apache-2.0
#ifndef MIXED_W2_W4_TENSOR_STORAGE_CHECK_H
#define MIXED_W2_W4_TENSOR_STORAGE_CHECK_H

#include <vector>

#include "opdev/op_executor.h"
#include "storage_bounds.h"

namespace gmm {
inline bool CheckTensorStorageBounds(const aclTensor* tensor, const char*, const char*)
{
    if (tensor == nullptr) {
        return false;
    }
    const auto& storage = tensor->GetStorageShape();
    uint64_t storageElements = 1;
    for (size_t index = 0; index < storage.GetDimNum(); ++index) {
        const int64_t dim = storage.GetDim(index);
        if (dim < 0 || (dim != 0 && storageElements > std::numeric_limits<uint64_t>::max() /
                                                              static_cast<uint64_t>(dim))) {
            return false;
        }
        storageElements *= static_cast<uint64_t>(dim);
    }
    const auto& shape = tensor->GetViewShape();
    const auto strides = tensor->GetViewStrides();
    if (shape.GetDimNum() != strides.size()) {
        return false;
    }
    std::vector<int64_t> dims(shape.GetDimNum());
    std::vector<int64_t> viewStrides(shape.GetDimNum());
    bool empty = false;
    for (size_t index = 0; index < shape.GetDimNum(); ++index) {
        dims[index] = shape.GetDim(index);
        viewStrides[index] = strides[index];
        empty = empty || dims[index] == 0;
    }
    return (empty || tensor->GetData() != nullptr) &&
           CheckViewStorageBounds(dims.data(), viewStrides.data(), dims.size(), tensor->GetViewOffset(),
                                  storageElements);
}
} // namespace gmm
#endif
