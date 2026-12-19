#pragma once

#include <cstdint>
#include <torch/extension.h>

namespace ascend_moonep::ops {

inline void CheckNpu(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must be an NPU tensor");
}

inline void CheckNpuContiguous(const torch::Tensor& tensor, const char* name) {
    CheckNpu(tensor, name);
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

// Planning reserves one destination and up to one duplicate group per route.
// dup_counts holds the lengths of the populated group and offset prefixes.
inline void CheckRoutingTableShapes(
    const torch::Tensor& dst,
    const torch::Tensor& dup_groups,
    const torch::Tensor& dup_loffs,
    const torch::Tensor& dup_counts,
    int64_t route_capacity) {
    TORCH_CHECK(dst.scalar_type() == torch::kInt32, "dst must be int32");
    TORCH_CHECK(dst.dim() == 1 && dst.size(0) == route_capacity,
                "dst must be int32 [S*K]");
    TORCH_CHECK(dup_groups.scalar_type() == torch::kInt32 &&
                dup_groups.dim() == 2 && dup_groups.size(0) == route_capacity &&
                dup_groups.size(1) == 3, "dup_groups must be int32 [S*K, 3]");
    TORCH_CHECK(dup_loffs.scalar_type() == torch::kInt32 &&
                dup_loffs.dim() == 1 && dup_loffs.size(0) == route_capacity,
                "dup_loffs must be int32 [S*K]");
    TORCH_CHECK(dup_counts.scalar_type() == torch::kInt32 &&
                dup_counts.dim() == 1 && dup_counts.size(0) == 2,
                "dup_counts must be int32 [2]");
}

}  // namespace ascend_moonep::ops
