// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "acl/acl.h"
#include "acl/acl_rt.h"

#ifndef VLLM_ASCEND_MOON_A5
extern "C" int launch_moon_filter(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, void*,
                                  uint32_t);
#endif

#ifdef VLLM_ASCEND_MOON_DEVICE
extern "C" int launch_moon_wide_device(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, void*,
                                      uint32_t);
extern "C" int launch_moon_device(uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, void*,
                                 uint32_t);
#endif

namespace {
constexpr int64_t kDmaAlignmentBytes = 32;
constexpr int64_t kStatusWords = kDmaAlignmentBytes / sizeof(int32_t);
constexpr int64_t kScratchWords = 9216 / sizeof(int32_t);
constexpr int64_t kRowWords = kStatusWords + kScratchWords;
// Match the group maxima and recovery packet in moon_wide.cpp.
constexpr int64_t kWideGroupCount = 4096;
constexpr int64_t kWidePacketPairs = 160;
constexpr int64_t kWideRowWords = kStatusWords + kWideGroupCount + 2 * kWidePacketPairs;
using Result = std::tuple<at::Tensor, at::Tensor>;

int64_t vector_cores() {
  int32_t device = 0;
  TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS);
  static thread_local int32_t last_device = -1;
  static thread_local int64_t last_cores = 0;
  if (device == last_device && last_cores > 0) {
    return last_cores;
  }
  int64_t cores = 0;
  TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0);
  last_device = device;
  last_cores = cores;
  return cores;
}

template <int64_t rowWords>
Result moon_meta(const at::Tensor& logits, const at::Tensor& k, const std::optional<at::Tensor>& p) {
  TORCH_CHECK(logits.dim() == 2 && logits.sym_size(1) == 248320 && logits.sym_size(0) >= 1 &&
              logits.sym_size(0) <= 128 && logits.scalar_type() == at::kFloat && logits.is_contiguous(),
              "expected contiguous FP32 logits [1..128, 248320]");
  auto rows = logits.sym_size(0);
  auto check = [&](const at::Tensor& t, at::ScalarType dtype) {
    TORCH_CHECK(t.device() == logits.device() && t.is_contiguous() && t.dim() == 1 && t.sym_size(0) == rows &&
                t.scalar_type() == dtype, "expected contiguous per-row int32 k and optional FP32 p on logits device");
  };
  check(k, at::kInt);
  if (p) check(*p, at::kFloat);
  auto state = at::empty_symint(c10::SymDimVector{rows * rowWords}, logits.options().dtype(at::kInt));
  return {at::empty_like(logits), state};
}

template <auto launch, int64_t rowWords = kRowWords>
Result try_moon(const at::Tensor& logits, const at::Tensor& k, const std::optional<at::Tensor>& p) {
  const c10::OptionalDeviceGuard guard(logits.device());
  auto result = moon_meta<rowWords>(logits, k, p);
  auto stream = c10_npu::getCurrentNPUStream().stream();
  at_npu::native::OpCommand cmd;
  cmd.Name("moon_filter");
  auto ptr = [](const at::Tensor& t) {
    auto data = static_cast<uint8_t*>(t.data_ptr());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(data) % kDmaAlignmentBytes == 0, "Moon requires 32-byte aligned inputs");
    return data;
  };
  uint32_t rows = logits.size(0);
  // Queue only addresses. Capturing tensor handles here retains entire batches
  // in the NPU command queue.
  auto input = ptr(logits);
  auto output = ptr(std::get<0>(result));
  auto state = ptr(std::get<1>(result));
  auto ks = ptr(k);
  auto ps = p ? ptr(*p) : nullptr;
  uint32_t blocks = std::min<int64_t>(32 * rows, vector_cores());
  cmd.SetCustomHandler([=]() -> int {
    return launch(input, output, state, ks, ps, rows, blocks, stream, 248320);
  });
  cmd.Run();
  return result;
}
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops) {
#ifndef VLLM_ASCEND_MOON_A5
  ops.def("_try_moon(Tensor logits, Tensor k, Tensor? p) -> (Tensor, Tensor)");
  ops.impl("_try_moon", c10::DispatchKey::PrivateUse1, &try_moon<launch_moon_filter>);
  ops.impl("_try_moon", c10::DispatchKey::Meta, &moon_meta<kRowWords>);
#endif
#ifdef VLLM_ASCEND_MOON_DEVICE
  ops.def("_moon_device(Tensor logits, Tensor k, Tensor? p) -> (Tensor, Tensor)");
  ops.impl("_moon_device", c10::DispatchKey::PrivateUse1, &try_moon<launch_moon_device>);
  ops.impl("_moon_device", c10::DispatchKey::Meta, &moon_meta<kRowWords>);
  ops.def("_moon_wide(Tensor logits, Tensor k, Tensor? p) -> (Tensor, Tensor)");
  ops.impl("_moon_wide", c10::DispatchKey::PrivateUse1, &try_moon<launch_moon_wide_device, kWideRowWords>);
  ops.impl("_moon_wide", c10::DispatchKey::Meta, &moon_meta<kWideRowWords>);
#endif
}
