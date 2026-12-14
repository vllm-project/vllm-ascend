// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"

void launch_small_k(uint8_t* input, uint8_t* output, uint8_t* status, uint8_t* scratch, uint32_t rows, uint32_t k,
                    float p, uint32_t blocks, void* stream);
void launch_moon24(uint8_t* input, uint8_t* output, uint8_t* status, uint8_t* scratch, uint32_t rows, uint32_t blocks,
                   void* stream);

namespace {
using Result = std::tuple<at::Tensor, at::Tensor>;

Result allocate_result(const at::Tensor& logits, int64_t k, double p, bool cooperative, bool moon24) {
  TORCH_CHECK(logits.dim() == 2 && logits.size(1) == 248320 && logits.size(0) >= 1 && logits.size(0) <= 96,
              "expected [1..96, 248320] logits");
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.is_contiguous(), "expected contiguous FP32 logits");
  TORCH_CHECK(!cooperative || logits.size(0) <= 32, "cooperative mode supports at most 32 rows");
  TORCH_CHECK(!moon24 || (!cooperative && logits.size(0) <= 32 && k == 20 && p == 0.95),
              "moon24 requires cooperative=False, at most 32 rows, k=20 and p=0.95");
  TORCH_CHECK(k >= 1 && k <= 31 && p > 0 && p <= 1 && static_cast<float>(p) > 0,
              "expected 1 <= k <= 31 and 0 < p <= 1");
  return {at::empty_like(logits), at::empty({logits.size(0), 8}, logits.options().dtype(at::kInt))};
}

Result try_small_k(const at::Tensor& logits, int64_t k, double p, bool cooperative, bool moon24) {
  const c10::OptionalDeviceGuard guard(logits.device());
  auto result = allocate_result(logits, k, p, cooperative, moon24);
  auto* input = static_cast<uint8_t*>(logits.data_ptr());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input) % 32 == 0, "expected 32-byte aligned logits");
  auto* output = static_cast<uint8_t*>(std::get<0>(result).data_ptr());
  auto* status = static_cast<uint8_t*>(std::get<1>(result).data_ptr());
  uint32_t rows = logits.size(0);
  // Moon24: 32 lanes, each with 24 pairs and eight copies of the ninth peak.
  auto workspace = (cooperative || moon24) ? at::empty({rows, moon24 ? 1792 : 256}, logits.options()) : at::Tensor();
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("small_k_filter");
  cmd.SetCustomHandler([=]() -> int {
    int32_t device = 0;
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS);
    TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0);
    auto* scratch = workspace.defined() ? static_cast<uint8_t*>(workspace.data_ptr()) : nullptr;
    if (moon24) {
      launch_moon24(input, output, status, scratch, rows, std::min<int64_t>(32 * rows, cores), stream);
      return 0;
    }
    uint32_t blocks = std::min<int64_t>(cooperative ? 4 * rows : rows, cores);
    launch_small_k(input, output, status, scratch, rows, k, p, blocks, stream);
    return 0;
  });
  cmd.Run();
  return result;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("_try_small_k(Tensor logits, int k, float p, bool cooperative=False, bool moon24=False) -> (Tensor, Tensor)");
  ops.impl("_try_small_k", torch::kPrivateUse1, &try_small_k);
  ops.impl("_try_small_k", c10::DispatchKey::Meta, &allocate_result);
}
