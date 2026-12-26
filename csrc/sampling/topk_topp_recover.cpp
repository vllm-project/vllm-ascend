// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <aclnnop/aclnn_apply_top_k_top_p.h>
#include <acl/acl.h>
#include <memory>

namespace {
using TensorHandle = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

TensorHandle descriptor(void* ptr, int64_t rows, int64_t cols, aclDataType dtype) {
  const int64_t shape[] = {rows, cols};
  const int64_t strides[] = {cols, 1};
  const int ndim = cols > 0 ? 2 : 1;
  return TensorHandle(
      aclCreateTensor(shape, ndim, dtype, cols > 0 ? strides : strides + 1, 0, ACL_FORMAT_ND, shape, ndim, ptr),
      &aclDestroyTensor);
}

int apply_reference(aclrtStream stream, void* x, void* k, void* p, void* out, int64_t rows, int64_t cols) {
  auto input = descriptor(x, rows, cols, ACL_FLOAT);
  auto limit = descriptor(k, rows, 0, ACL_INT32);
  auto probability = descriptor(p, rows, 0, ACL_FLOAT);
  auto output = descriptor(out, rows, cols, ACL_FLOAT);
  if (!input || !limit || !probability || !output) return ACL_ERROR_INVALID_PARAM;
  uint64_t bytes = 0;
  aclOpExecutor* executor = nullptr;
  auto rc =
      aclnnApplyTopKTopPGetWorkspaceSize(input.get(), probability.get(), limit.get(), output.get(), &bytes, &executor);
  if (rc != ACL_SUCCESS) return rc;
  // Allocate only on retry. Finish the ACLNN call before releasing its workspace.
  void* scratch = nullptr;
  if (bytes) {
    rc = aclrtMalloc(&scratch, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    if (rc != ACL_SUCCESS) return rc;
  }
  rc = aclnnApplyTopKTopP(scratch, bytes, executor, stream);
  if (rc == ACL_SUCCESS) rc = aclrtSynchronizeStream(stream);
  if (scratch) {
    auto freed = aclrtFree(scratch);
    if (rc == ACL_SUCCESS) rc = freed;
  }
  return rc;
}

void recover_topk_topp(const at::Tensor& x, const at::Tensor& k, const at::Tensor& p, const at::Tensor& flag,
                       const at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && x.numel() > 0 && x.sizes() == out.sizes() && x.scalar_type() == at::kFloat &&
                  out.scalar_type() == at::kFloat,
              "Expected matching nonempty FP32 logits and output matrices");
  TORCH_CHECK(k.dim() == 1 && p.dim() == 1 && k.numel() == x.size(0) && p.numel() == x.size(0) &&
                  k.scalar_type() == at::kInt && p.scalar_type() == at::kFloat,
              "Expected one int32 K and FP32 P per row");
  TORCH_CHECK(flag.numel() == 1 && flag.scalar_type() == at::kBool, "Expected a single retry flag");
  TORCH_CHECK(!x.is_alias_of(out) && !p.is_alias_of(out) && !k.is_alias_of(out) && !flag.is_alias_of(out),
              "Recovery output must not alias any input");
  const auto task_stream = c10_npu::getCurrentNPUStream();
  for (const auto* t : {&x, &k, &p, &flag, &out}) {
    TORCH_CHECK(t->device().type() == c10::DeviceType::PrivateUse1 &&
                    t->device().index() == task_stream.device_index() && t->is_contiguous(),
                "Expected current-device, contiguous sampler tensors");
  }
  // The task queue consumer waits for one device predicate in stream order.
  // Never re-enter torch_npu dispatch or release tensor owners on that thread.
  // The caller records cross-stream inputs before submitting this command.
  auto submit = [task_stream, input = x.data_ptr(), limit = k.data_ptr(), prob = p.data_ptr(), pred = flag.data_ptr(),
                 output = out.data_ptr(), rows = x.size(0), width = x.size(1)]() -> int {
    const auto stream = task_stream.stream(false);
    auto rc = aclrtSynchronizeStream(stream);
    if (rc != ACL_SUCCESS) return rc;
    uint8_t required = 0;
    rc = aclrtMemcpy(&required, sizeof(required), pred, sizeof(required), ACL_MEMCPY_DEVICE_TO_HOST);
    if (rc != ACL_SUCCESS || !required) return rc;
    return apply_reference(stream, input, limit, prob, output, rows, width);
  };
  at_npu::native::OpCommand::RunOpApiV2("TopKTopPRecover", submit);
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def("topk_topp_recover_(Tensor x, Tensor k, Tensor p, Tensor flag, Tensor(a!) out) -> ()");
  m.impl("topk_topp_recover_", c10::DispatchKey::PrivateUse1, &recover_topk_topp);
}
}  // namespace
