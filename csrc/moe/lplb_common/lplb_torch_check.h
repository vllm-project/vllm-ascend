/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lplb_torch_check.h
 * \brief Shared host-side argument validation of the LPLB routing torch
 * adapters (csrc/moe/lplb_<op>/<op>_torch_adpt.h).
 */

#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace vllm_ascend {
namespace lplb {

inline constexpr int64_t kMaxInt32 = 2147483647;
// Cap on relief solve passes; the planner builds plans with the same limit.
inline constexpr int64_t kMaxPasses = 64;

inline void CheckNpuInt32(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.scalar_type() == at::kInt, name, " must be int32");
    TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
                name, " must live on NPU");
}

inline void CheckNpuInt32Contiguous(const at::Tensor& tensor, const char* name)
{
    CheckNpuInt32(tensor, name);
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

inline void CheckIds(const at::Tensor& ids)
{
    TORCH_CHECK(ids.is_contiguous() && ids.scalar_type() == at::kInt &&
                    ids.device().type() == c10::DeviceType::PrivateUse1 && ids.numel() > 0 &&
                    ids.numel() <= kMaxInt32 / 499,
                "lplb ops: expected contiguous NPU int32 IDs within count range");
}

}  // namespace lplb
}  // namespace vllm_ascend
