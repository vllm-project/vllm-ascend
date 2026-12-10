// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#ifndef VLLM_ASCEND_DEVICE_ALL_TO_ALL_V_TORCH_ADPT_H
#define VLLM_ASCEND_DEVICE_ALL_TO_ALL_V_TORCH_ADPT_H

#include <torch/extension.h>
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend {
inline void check_device_all_to_all_v(const at::Tensor& send, const at::Tensor& rowCountsAndOffsets,
                                      const at::Tensor& recv, const std::string& group, int64_t rankSize) {
  TORCH_CHECK(rankSize >= 1 && rankSize <= 128, "EP size must be in [1, 128]");
  TORCH_CHECK(!group.empty() && group.size() < 128, "Invalid HCCL group name");
  TORCH_CHECK(send.dim() == 2 && recv.dim() == 2, "Payloads must be two-dimensional");
  TORCH_CHECK(send.size(0) >= 1 && recv.size(0) >= 1 && send.size(1) > 0,
              "Payload buffers must reserve at least one row");
  TORCH_CHECK(send.size(1) == recv.size(1), "Payload widths must agree");
  TORCH_CHECK(send.scalar_type() == recv.scalar_type(), "Payload dtypes must agree");
  TORCH_CHECK(send.scalar_type() == at::kBFloat16 || send.scalar_type() == at::kHalf ||
                  send.scalar_type() == at::kFloat || send.scalar_type() == at::kLong,
              "Unsupported AlltoAllV payload dtype");
  TORCH_CHECK(rowCountsAndOffsets.dim() == 2 && rowCountsAndOffsets.size(0) == 4 &&
                  rowCountsAndOffsets.size(1) == rankSize && rowCountsAndOffsets.scalar_type() == at::kLong,
              "Counts and offsets must be INT64 [4, EP size]");
  TORCH_CHECK(send.is_contiguous() && rowCountsAndOffsets.is_contiguous() && recv.is_contiguous(),
              "AlltoAllV buffers must be contiguous");
  TORCH_CHECK(send.device() == rowCountsAndOffsets.device() && send.device() == recv.device(),
              "AlltoAllV buffers must be on the same device");
}

inline void npu_device_all_to_all_v(const at::Tensor& send, const at::Tensor& rowCountsAndOffsets, at::Tensor& recv,
                                    const std::string& group, int64_t rankSize) {
  check_device_all_to_all_v(send, rowCountsAndOffsets, recv, group, rankSize);
  TORCH_CHECK(send.data_ptr() != recv.data_ptr(), "In-place AlltoAllV is not supported");
  auto capacity = recv.size(0);
  const char* groupName = group.c_str();
  EXEC_NPU_CMD(aclnnInnerDeviceAllToAllV, send, rowCountsAndOffsets, groupName, rankSize, capacity, recv);
}

inline void meta_device_all_to_all_v(const at::Tensor& send, const at::Tensor& rowCountsAndOffsets, at::Tensor& recv,
                                     const std::string& group, int64_t rankSize) {
  check_device_all_to_all_v(send, rowCountsAndOffsets, recv, group, rankSize);
}
}  // namespace vllm_ascend

#endif
