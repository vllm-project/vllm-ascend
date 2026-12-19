// SPDX-License-Identifier: Apache-2.0
// Register only the MegaMoE API. The external DeepGEMM wheel owns GEMM,
// epilogue and attention bindings and can be imported in the same worker.
// HCCL must precede torch_npu, and the MegaMoE header expects ceil_div.
// clang-format off
#include <hccl/hccl.h>
#include <torch/python.h>

#include "utils/math.hpp"
#include "apis/mega_moe.hpp"
#include <torch_npu/csrc/core/npu/NPUStream.h>
// clang-format on

aclrtStream deep_gemm::get_current_npu_stream() { return c10_npu::getCurrentNPUStream(); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("init", &deep_gemm::init_jit);
  deep_gemm::mega_moe::register_apis(m);
}
