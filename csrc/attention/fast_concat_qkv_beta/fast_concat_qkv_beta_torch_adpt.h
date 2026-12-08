// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/op_api_common.h"
#include <acl/acl_rt.h>
#include <algorithm>
#include <limits>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace vllm_ascend {
inline at::Tensor fastConcatQkvBeta(const at::Tensor& qkv, const at::Tensor& beta) {
  TORCH_CHECK(qkv.dim() == 2 && beta.dim() == 2 && qkv.size(0) == beta.size(0),
              "fast_concat_qkv_beta expects matching 2D tensors");
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && beta.scalar_type() == at::kBFloat16,
              "fast_concat_qkv_beta expects bfloat16 tensors");
  TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1 && qkv.device() == beta.device(),
              "fast_concat_qkv_beta expects qkv and beta on the same NPU device");
  const int64_t numRows = qkv.size(0);
  const int64_t qkvWidth = qkv.size(1);
  const int64_t betaWidth = beta.size(1);
#ifdef VLLM_ASCEND_FAST_CONCAT_A3
  const bool narrowBeta = betaWidth == 6;
#else
  constexpr bool narrowBeta = false;
#endif
  TORCH_CHECK(
      qkvWidth > 0 && qkvWidth % 16 == 0 && (narrowBeta || betaWidth >= 12) && betaWidth % 2 == 0 &&
          qkvWidth <= 7680 && betaWidth <= 7680 - qkvWidth,
      "fast_concat_qkv_beta unsupported width");

  c10_npu::NPUGuard guard(qkv.device());
  at::Tensor qkvC = qkv.contiguous();
  at::Tensor packed = at::empty({numRows, qkvWidth + betaWidth}, qkvC.options());
  if (numRows == 0) {
    return packed;
  }

  uint32_t vectorCores = 0;
  const auto status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vectorCores);
  TORCH_CHECK(status == ACL_SUCCESS && vectorCores > 0, "Could not query available AIV cores: ", status);
  const int64_t availableAiv = vectorCores;
  TORCH_CHECK(numRows <= std::numeric_limits<int32_t>::max() - std::min(numRows, availableAiv),
              "fast_concat_qkv_beta too many rows");

  const bool paddedBeta = (narrowBeta || betaWidth == 12) && beta.stride(0) == 16 && beta.stride(1) == 1;
  // Pass the contiguous storage span for the strided view. Stop at the last
  // logical element so sliced storage does not need padding after its last row.
  at::Tensor betaInput = paddedBeta ? beta.as_strided({(numRows - 1) * 16 + betaWidth}, {1}) : beta.contiguous();
  EXEC_NPU_CMD(aclnnFastConcatQkvBeta, qkvC, betaInput, availableAiv, packed);
  return packed;
}

inline at::Tensor fastConcatQkvBetaMeta(const at::Tensor& qkv, const at::Tensor& beta) {
  return at::empty({qkv.size(0), qkv.size(1) + beta.size(1)}, qkv.options());
}
}  // namespace vllm_ascend
