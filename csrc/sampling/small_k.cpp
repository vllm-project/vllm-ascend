// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"

void launch_small_k(uint8_t* input, uint8_t* output, uint8_t* status, uint8_t* scratch, uint32_t rows, uint32_t k, float p,
                    uint32_t blocks, void* stream);

namespace {
using Result = std::tuple<at::Tensor, at::Tensor>;

Result allocate_result(const at::Tensor& logits, int64_t k, double p, bool cooperative) {
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) == 248320 && logits.size(0) >= 1 && logits.size(0) <= 96,
              "expected [1..96, 248320] logits");
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.is_contiguous(), "expected contiguous FP32 logits");
  TORCH_CHECK(!cooperative || logits.size(0) <= 32, "cooperative mode supports at most 32 rows");
  TORCH_CHECK(k >= 1 && k <= 31 && p > 0 && p <= 1 && static_cast<float>(p) > 0, "expected 1 <= k <= 31 and 0 < p <= 1");
  return {at::empty_like(logits), at::empty({logits.size(0), 8}, logits.options().dtype(at::kInt))};
}

Result try_small_k(const at::Tensor& logits, int64_t k, double p, bool cooperative) {
  const c10::OptionalDeviceGuard guard(logits.device());
  auto result = allocate_result(logits, k, p, cooperative);
  auto* input = static_cast<uint8_t*>(logits.data_ptr());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input) % 32 == 0, "expected 32-byte aligned logits");
  auto* output = static_cast<uint8_t*>(std::get<0>(result).data_ptr());
  auto* status = static_cast<uint8_t*>(std::get<1>(result).data_ptr());
  uint32_t rows = logits.size(0);
  // Four disjoint 256-byte lists per row, shared by two launches on the current stream.
  auto workspace = cooperative ? at::empty({rows, 256}, logits.options()) : at::Tensor();
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("small_k_filter");
  cmd.SetCustomHandler([=]() -> int {
    int32_t device = 0;
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS);
    TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0);
    auto* scratch = cooperative ? static_cast<uint8_t*>(workspace.data_ptr()) : nullptr;
    uint32_t blocks = std::min<int64_t>(cooperative ? 4 * rows : rows, cores);
    launch_small_k(input, output, status, scratch, rows, k, p, blocks, stream);
    return 0;
  });
  cmd.Run();
  return result;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("_try_small_k(Tensor logits, int k, float p, bool cooperative=False) -> (Tensor, Tensor)");
  ops.impl("_try_small_k", torch::kPrivateUse1, &try_small_k);
  ops.impl("_try_small_k", c10::DispatchKey::Meta, &allocate_result);
}
