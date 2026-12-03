// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM Ascend project.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {
using Launch = int (*)(void**, const int64_t*, void*);
struct Kernel {
  void* library;
  Launch launch;
  std::string name;
  int64_t tensors;
  int64_t scalars;
};
struct Registry {
  std::mutex mutex;
  std::vector<std::shared_ptr<Kernel>> kernels;
};
// Artifacts and their code remain alive for this worker's entire lifetime,
// including asynchronous callbacks and graph replays after Python objects die.
Registry& registry() {
  static auto* value = new Registry();
  return *value;
}
int64_t load_kernel(const std::string& path, const std::string& name, int64_t tensors, int64_t scalars) {
  TORCH_CHECK(!path.empty() && path[0] == '/', "artifact path must be absolute");
  TORCH_CHECK(tensors > 0 && scalars >= 0, "invalid artifact signature");
  void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  TORCH_CHECK(library != nullptr, "cannot load TileLang artifact: ", dlerror());
  auto launch = reinterpret_cast<Launch>(dlsym(library, "gdn_launch"));
  if (launch == nullptr) {
    std::string error = dlerror();
    dlclose(library);
    TORCH_CHECK(false, "artifact has no gdn_launch ABI: ", error);
  }
  auto kernel = std::make_shared<Kernel>(Kernel{library, launch, name, tensors, scalars});
  auto& state = registry();
  std::lock_guard<std::mutex> lock(state.mutex);
  state.kernels.push_back(std::move(kernel));
  return static_cast<int64_t>(state.kernels.size() - 1);
}
struct Invocation {
  std::shared_ptr<Kernel> kernel;
  std::vector<void*> pointers;
  std::vector<int64_t> scalars;
};
void launch_out(int64_t id, at::TensorList inputs, at::TensorList outputs, at::IntArrayRef scalars,
                bool stream_ordered) {
  auto invocation = std::make_shared<Invocation>();
  {
    auto& state = registry();
    std::lock_guard<std::mutex> lock(state.mutex);
    TORCH_CHECK(id >= 0 && id < static_cast<int64_t>(state.kernels.size()), "invalid kernel handle");
    invocation->kernel = state.kernels[id];
  }
  TORCH_CHECK(inputs.size() + outputs.size() == invocation->kernel->tensors, "artifact tensor count mismatch");
  TORCH_CHECK(scalars.size() == invocation->kernel->scalars, "artifact scalar count mismatch");
  TORCH_CHECK(!inputs.empty(), "a device input is required");
  auto device = inputs[0].device();
  TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "TileLang GDN requires NPU tensors");
  invocation->pointers.reserve(inputs.size() + outputs.size());
  invocation->scalars.assign(scalars.begin(), scalars.end());
  const c10_npu::NPUGuard device_guard(device);
  auto stream = c10_npu::getCurrentNPUStream(device.index());
  auto capture_pointer = [&](const at::Tensor& tensor) {
    TORCH_CHECK(tensor.device() == device, "all artifact buffers must be on one NPU");
    // Tensor strides are validated/passed explicitly by the runtime. Do not
    // insert contiguous copies here or fetch a raw stream on the caller thread.
    if (!stream_ordered) {
      c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    }
    invocation->pointers.push_back(tensor.data_ptr());
  };
  for (const auto& tensor : inputs) capture_pointer(tensor);
  for (const auto& tensor : outputs) capture_pointer(tensor);
  // The integration guarantees same-stream production and consumption for
  // temporary inputs/output; runtime buffers and model weights stay alive.
  // Some torch-npu versions defer frees even when recordStream names the
  // allocation stream. Avoid that redundant event protection in this path.
  // Standalone callers default to recordStream for cross-stream protection.
  // Retaining
  // Tensor owners in queued callbacks delays reuse until the host consumer
  // catches up, retaining large activations from many model layers at once.
  // Capture addresses while the arguments are alive, enqueue before returning,
  // and let normal stream-ordered allocation manage their device lifetime.
  auto handler = [invocation, stream]() -> int {
    return invocation->kernel->launch(invocation->pointers.data(), invocation->scalars.data(), stream.stream(false));
  };
  at_npu::native::OpCommand::RunOpApiV2(invocation->kernel->name, handler);
}
void launch_meta(int64_t, at::TensorList, at::TensorList, at::IntArrayRef, bool) {
  // Outputs are explicit. Meta/Fake never loads code or accesses an NPU stream.
}
}  // namespace

TORCH_LIBRARY(ascend_tilelang_gdn, m) {
  m.def("load_kernel(str path, str name, int tensors, int scalars) -> int", &load_kernel);
  m.def(
      "launch_out(int handle, Tensor[] inputs, Tensor(a!)[] outputs, int[] scalars, bool stream_ordered=False) -> ()");
}
TORCH_LIBRARY_IMPL(ascend_tilelang_gdn, PrivateUse1, m) { m.impl("launch_out", &launch_out); }
TORCH_LIBRARY_IMPL(ascend_tilelang_gdn, Meta, m) { m.impl("launch_out", &launch_meta); }
