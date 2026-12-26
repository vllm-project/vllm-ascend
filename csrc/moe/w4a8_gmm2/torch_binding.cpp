// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <ATen/ATen.h>
#include <torch/library.h>
#include <acl/acl.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "w4a8_gmm2.h"

namespace vllm_ascend::w4a8 {
namespace {
using at::Tensor;
constexpr int64_t INT4_PER_WORD = 8;

Tensor Meta(const Tensor& x, const Tensor& weight, const Tensor& scale, const Tensor& bias, const Tensor& perToken,
            const Tensor& counts) {
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kChar, "expected INT8 x [M, K]");
  TORCH_CHECK(weight.dim() == 3 && weight.scalar_type() == at::kInt, "expected packed INT4 weight [E, K, N/8]");
  const auto m = x.size(0), k = x.size(1), e = weight.size(0);
  TORCH_CHECK(m > 0 && m <= MAX_ROWS && (k == 512 || k == 1024) && weight.size(1) == k, "unsupported M or K");
  TORCH_CHECK(e > 0 && e <= MAX_EXPERTS && e % 4 == 0, "expert count must be a multiple of four up to ", MAX_EXPERTS);
  TORCH_CHECK(weight.size(2) > 0 && weight.size(2) <= MAX_N / INT4_PER_WORD, "unsupported packed width");
  const auto n = weight.size(2) * INT4_PER_WORD;
  TORCH_CHECK(n % TILE_N == 0, "N must be a multiple of ", TILE_N);
  TORCH_CHECK(scale.scalar_type() == at::kLong && scale.sizes() == at::IntArrayRef({e, 1, n}),
              "expected INT64 scale [E, 1, N]");
  TORCH_CHECK(bias.scalar_type() == at::kFloat && bias.sizes() == at::IntArrayRef({e, n}), "expected FP32 bias [E, N]");
  TORCH_CHECK(perToken.scalar_type() == at::kFloat && perToken.sizes() == at::IntArrayRef({m}),
              "expected FP32 per-token scale [M]");
  TORCH_CHECK(counts.scalar_type() == at::kLong && counts.sizes() == at::IntArrayRef({e}), "expected INT64 counts [E]");
  for (const auto* t : {&x, &weight, &scale, &bias, &perToken, &counts}) {
    TORCH_CHECK(t->device() == x.device() && t->is_contiguous() && t->storage_offset() == 0,
                "expected contiguous tensors at storage offset zero on the same device");
  }
  return at::empty({m, n}, x.options().dtype(at::kBFloat16));
}

Tensor Run(const Tensor& x, const Tensor& weight, const Tensor& scale, const Tensor& bias, const Tensor& perToken,
           const Tensor& counts) {
  TORCH_CHECK(x.device().type() == c10::DeviceType::PrivateUse1, "expected NPU input");
  const c10_npu::NPUGuard guard(x.device());
  Tensor output = Meta(x, weight, scale, bias, perToken, counts);
  TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ,
              "expected FRACTAL_NZ weight");
  for (const auto* t : {&x, &scale, &bias, &perToken, &counts}) {
    TORCH_CHECK(at_npu::native::custom_ops::get_npu_format(*t) == ACL_FORMAT_ND, "expected ND inputs except weight");
  }
  int64_t cubeCores = 0;
  TORCH_CHECK(
      aclrtGetDeviceInfo(x.get_device(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cubeCores) == ACL_SUCCESS && cubeCores > 0,
      "failed to query the number of cube cores");
  Tensor table = at::empty({TABLE_WORDS}, x.options().dtype(at::kInt));
  Tensor packed = at::empty_like(x);
  Tensor partial = at::empty({2 * x.size(0), output.size(1)}, x.options().dtype(at::kHalf));
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("w4a8_gmm2");
  cmd.SetCustomHandler([=]() -> int {
    auto ptr = [](const Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    Launch(stream, ptr(x), ptr(weight), ptr(scale), ptr(bias), ptr(perToken), ptr(counts), ptr(table), ptr(packed),
           ptr(partial), ptr(output), x.size(0), weight.size(0), x.size(1), output.size(1), cubeCores);
    return 0;
  });
  cmd.Run();
  return output;
}
}  // namespace
}  // namespace vllm_ascend::w4a8

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def(
      "w4a8_gmm2(Tensor x, Tensor weight, Tensor scale, Tensor bias, Tensor per_token_scale, Tensor counts) -> Tensor");
  ops.impl("w4a8_gmm2", c10::DispatchKey::PrivateUse1, &vllm_ascend::w4a8::Run);
  ops.impl("w4a8_gmm2", c10::DispatchKey::Meta, &vllm_ascend::w4a8::Meta);
}
