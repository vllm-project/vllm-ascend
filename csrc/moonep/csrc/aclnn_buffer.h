// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <torch_npu/csrc/aten/common/from_blob.h>

// CANN uses byte descriptors for the preallocated communication buffers.
// The original tensors own these addresses. The descriptors enqueue work on
// the same stream and do not allocate or copy the payload.
inline at::Tensor ByteView(void* data, int64_t bytes)
{
    if (data == nullptr || bytes == 0) {
        return {};
    }
    return at_npu::native::from_blob(data, {bytes}, [](void*) {}, at::TensorOptions().dtype(at::kByte));
}

inline at::Tensor ByteView(const at::Tensor& tensor)
{
    return tensor.defined() ? ByteView(tensor.data_ptr(), tensor.nbytes()) : at::Tensor{};
}
