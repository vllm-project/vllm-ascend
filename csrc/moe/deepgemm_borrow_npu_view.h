/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <torch_npu/csrc/aten/common/from_blob.h>

namespace vllm_ascend {

// DeepGEMM returns row-major views of borrowed HCCL storage. Give ACLNN an
// NPUStorageImpl descriptor without copying data or changing its layout.
inline at::Tensor deepgemm_borrow_npu_view(const at::Tensor& view, const at::Tensor& owner)
{
    TORCH_CHECK(view.is_contiguous() && owner.is_contiguous() &&
                view.device() == owner.device() && owner.scalar_type() == at::kChar,
                "Expected a contiguous view and its symmetric NPU buffer");
    const auto address = reinterpret_cast<uintptr_t>(view.data_ptr());
    const auto base = reinterpret_cast<uintptr_t>(owner.data_ptr());
    TORCH_CHECK(address >= base && address - base <= owner.nbytes() &&
                view.nbytes() <= owner.nbytes() - (address - base),
                "DeepGEMM view must stay within the symmetric buffer");
    return at_npu::native::from_blob(view.data_ptr(), view.sizes(),
                                     [owner](void*) {}, view.options());
}

} // namespace vllm_ascend
