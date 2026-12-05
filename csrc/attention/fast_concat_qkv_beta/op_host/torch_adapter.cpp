// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include "../op_kernel/fast_concat_qkv_beta.h"

namespace {
using at::Tensor;
Tensor fastConcatQkvBeta(const Tensor& qkv, const Tensor& beta) {
  TORCH_CHECK(qkv.dim() == 2 && beta.dim() == 2 && qkv.size(0) == beta.size(0),
              "fast_concat_qkv_beta expects matching 2D tensors");
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16 && beta.scalar_type() == at::kBFloat16,
              "fast_concat_qkv_beta expects bfloat16 tensors");
  TORCH_CHECK(qkv.device().type() == c10::DeviceType::PrivateUse1 && qkv.device() == beta.device(),
              "fast_concat_qkv_beta expects qkv and beta on the same NPU device");
  const int64_t numRows = qkv.size(0);
  const int64_t qkvWidth = qkv.size(1);
  const int64_t betaWidth = beta.size(1);
  // Leave room for the 64-block partition's round-up in device int32 arithmetic.
  TORCH_CHECK(numRows <= std::numeric_limits<int32_t>::max() - 64, "fast_concat_qkv_beta too many rows");
  TORCH_CHECK(
      qkvWidth > 0 && (qkvWidth % 16 == 0) && betaWidth >= 12 && (betaWidth % 2 == 0) && (qkvWidth + betaWidth) <= 7680,
      "fast_concat_qkv_beta unsupported width");

  const int64_t blockDim = std::min<int64_t>(64, numRows);
  c10_npu::NPUGuard guard(qkv.device());
  Tensor qkvC = qkv.contiguous();
  Tensor betaC = beta.contiguous();
  Tensor packed = at::empty({numRows, qkvWidth + betaWidth}, qkvC.options());
  if (numRows == 0) {
    return packed;
  }

  auto stream = c10_npu::getCurrentNPUStream();

  const int32_t rI = static_cast<int32_t>(numRows);
  const int32_t qwI = static_cast<int32_t>(qkvWidth);
  const int32_t bwI = static_cast<int32_t>(betaWidth);

  at_npu::native::OpCommand::RunOpApiV2("FastConcatQkvBeta", [=]() -> int {
    return launch_fast_concat_qkv_beta(stream.stream(false), static_cast<uint32_t>(blockDim), qkvC.data_ptr(),
                                       betaC.data_ptr(), packed.data_ptr(), rI, qwI, bwI);
  });
  return packed;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) { m.def("fast_concat_qkv_beta(Tensor qkv, Tensor beta) -> Tensor"); }

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) { m.impl("fast_concat_qkv_beta", &fastConcatQkvBeta); }

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
  m.impl("fast_concat_qkv_beta", [](const Tensor& qkv, const Tensor& beta) {
    return at::empty({qkv.size(0), qkv.size(1) + beta.size(1)}, qkv.options());
  });
}
