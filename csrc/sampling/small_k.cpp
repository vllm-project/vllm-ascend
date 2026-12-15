// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"

void launch_small_k(uint8_t* input, uint8_t* output, uint8_t* status, uint8_t* scratch, uint32_t rows, uint32_t k,
                    float p, uint32_t blocks, void* stream);
void launch_moon24(uint8_t* input, uint8_t* output, uint8_t* status, uint8_t* scratch, uint8_t* ks, uint8_t* ps,
                   uint32_t rows, uint32_t blocks, void* stream, uint32_t width);

namespace {
using Result = std::tuple<at::Tensor, at::Tensor>;

Result allocate_result(const at::Tensor& logits) {
  TORCH_CHECK(logits.scalar_type() == at::kFloat && logits.is_contiguous(), "expected contiguous FP32 logits");
  auto status =
      at::empty_symint(c10::SymDimVector{logits.sym_size(0), c10::SymInt(8)}, logits.options().dtype(at::kInt));
  return {at::empty_like(logits), status};
}

Result small_k_meta(const at::Tensor& logits, int64_t k, double p, bool cooperative) {
  TORCH_CHECK(logits.dim() == 2 && logits.sym_size(1) == 248320 && logits.sym_size(0) >= 1 && logits.sym_size(0) <= 96,
              "expected [1..96, 248320] logits");
  TORCH_CHECK(!cooperative || logits.sym_size(0) <= 32, "cooperative mode supports at most 32 rows");
  TORCH_CHECK(k >= 1 && k <= 31 && p > 0 && p <= 1 && static_cast<float>(p) > 0,
              "expected 1 <= k <= 31 and 0 < p <= 1");
  return allocate_result(logits);
}

Result moon24_meta(const at::Tensor& logits, const at::Tensor& ks, const at::Tensor& ps) {
  TORCH_CHECK(logits.dim() == 2 && logits.sym_size(0) >= 1 && logits.sym_size(0) <= 128 && logits.sym_size(1) >= 4096 &&
                  logits.sym_size(1) <= 1048576,
              "expected [1..128, 4096..1048576] logits");
  TORCH_CHECK(ks.device() == logits.device() && ps.device() == logits.device(), "expected k/p on logits device");
  TORCH_CHECK(
      ks.dim() == 1 && ks.sym_size(0) == logits.sym_size(0) && ks.is_contiguous() && ks.scalar_type() == at::kInt,
      "expected contiguous int32 k per row");
  TORCH_CHECK(
      ps.dim() == 1 && ps.sym_size(0) == logits.sym_size(0) && ps.is_contiguous() && ps.scalar_type() == at::kFloat,
      "expected contiguous FP32 p per row");
  return allocate_result(logits);
}

int64_t vector_cores() {
  int32_t device = 0;
  int64_t cores = 0;
  TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS);
  TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0);
  return cores;
}

Result try_moon24(const at::Tensor& logits, const at::Tensor& ks, const at::Tensor& ps) {
  const c10::OptionalDeviceGuard guard(logits.device());
  auto result = moon24_meta(logits, ks, ps);
  // 32 lanes, each with 24 (score, ID) pairs and eight copies of its bound.
  auto workspace = at::empty({logits.size(0), 1792}, logits.options());
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("moon24_filter");
  cmd.SetCustomHandler([=]() -> int {
    uint32_t rows = logits.size(0);
    auto ptr = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    launch_moon24(ptr(logits), ptr(std::get<0>(result)), ptr(std::get<1>(result)), ptr(workspace), ptr(ks), ptr(ps),
                  rows, std::min<int64_t>(32 * rows, vector_cores()), stream, logits.size(1));
    return 0;
  });
  cmd.Run();
  return result;
}

Result try_small_k(const at::Tensor& logits, int64_t k, double p, bool cooperative) {
  const c10::OptionalDeviceGuard guard(logits.device());
  auto result = small_k_meta(logits, k, p, cooperative);
  auto* input = static_cast<uint8_t*>(logits.data_ptr());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input) % 32 == 0, "expected 32-byte aligned logits");
  auto* output = static_cast<uint8_t*>(std::get<0>(result).data_ptr());
  auto* status = static_cast<uint8_t*>(std::get<1>(result).data_ptr());
  uint32_t rows = logits.size(0);
  auto workspace = cooperative ? at::empty({rows, 256}, logits.options()) : at::Tensor();
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("small_k_filter");
  cmd.SetCustomHandler([=]() -> int {
    auto* scratch = workspace.defined() ? static_cast<uint8_t*>(workspace.data_ptr()) : nullptr;
    uint32_t blocks = std::min<int64_t>(cooperative ? 4 * rows : rows, vector_cores());
    launch_small_k(input, output, status, scratch, rows, k, p, blocks, stream);
    return 0;
  });
  cmd.Run();
  return result;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
  ops.def("_try_moon24(Tensor logits, Tensor k, Tensor p) -> (Tensor, Tensor)");
  ops.impl("_try_moon24", torch::kPrivateUse1, &try_moon24);
  ops.impl("_try_moon24", c10::DispatchKey::Meta, &moon24_meta);
  ops.def("_try_small_k(Tensor logits, int k, float p, bool cooperative=False) -> (Tensor, Tensor)");
  ops.impl("_try_small_k", torch::kPrivateUse1, &try_small_k);
  ops.impl("_try_small_k", c10::DispatchKey::Meta, &small_k_meta);
}
