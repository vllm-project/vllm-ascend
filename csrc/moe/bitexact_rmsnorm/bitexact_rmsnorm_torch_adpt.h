/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include "acl/acl_rt.h"

namespace vllm_ascend {

inline at::Tensor npu_bitexact_rmsnorm(
    const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& mean,
    const at::Tensor& te, const at::Tensor& to, double epsilon)
{
    constexpr int64_t SUPPORTED_HIDDEN = 5120;
    constexpr int64_t LUT_ENTRIES = 1LL << 23;
    constexpr int64_t MAX_BLOCKS = 24;

    TORCH_CHECK(x.scalar_type() == at::kBFloat16,
                "npu_bitexact_rmsnorm only supports bfloat16 input");
    TORCH_CHECK(gamma.scalar_type() == at::kBFloat16,
                "npu_bitexact_rmsnorm only supports bfloat16 gamma");
    TORCH_CHECK(mean.scalar_type() == at::kFloat,
                "npu_bitexact_rmsnorm expects an fp32 per-row variance");
    TORCH_CHECK(te.scalar_type() == at::kUInt32 && to.scalar_type() == at::kUInt32,
                "npu_bitexact_rmsnorm expects uint32 rsqrt tables");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == SUPPORTED_HIDDEN,
                "npu_bitexact_rmsnorm expects shape [rows, 5120]");
    TORCH_CHECK(gamma.dim() == 1 && gamma.numel() == SUPPORTED_HIDDEN,
                "npu_bitexact_rmsnorm expects gamma with 5120 elements");
    TORCH_CHECK(mean.dim() == 2 && mean.numel() == x.size(0),
                "npu_bitexact_rmsnorm expects one variance per row");
    TORCH_CHECK(te.numel() == LUT_ENTRIES && to.numel() == LUT_ENTRIES,
                "npu_bitexact_rmsnorm expects 2^23 entries in each rsqrt table");
    TORCH_CHECK(x.is_contiguous() && gamma.is_contiguous() && mean.is_contiguous(),
                "npu_bitexact_rmsnorm expects contiguous tensors");
    TORCH_CHECK(std::isfinite(epsilon)
                && epsilon >= std::numeric_limits<float>::min(),
                "npu_bitexact_rmsnorm requires a finite epsilon at or above "
                "the smallest normal fp32 (2^-126)");

    at::Tensor y = at::empty(x.sizes(), x.options());
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    const int64_t rows = x.size(0);
    const int32_t num_blocks = static_cast<int32_t>(std::min(rows, MAX_BLOCKS));
    bitexact_rmsnorm_impl(
        x.data_ptr(), gamma.data_ptr(), y.data_ptr(), mean.data_ptr(),
        te.data_ptr(), to.data_ptr(), static_cast<int32_t>(rows),
        static_cast<int32_t>(SUPPORTED_HIDDEN), static_cast<float>(epsilon),
        num_blocks, stream);
    return y;
}

}  // namespace vllm_ascend
