// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <limits>
#include "../op_kernel/mega_post_sfa_gate.h"

namespace {
using at::Tensor;

int64_t checkedOutputElements(int64_t tLocal, int64_t tpSize, int64_t chunkSize, int64_t gateCap, int64_t oCap) {
  TORCH_CHECK(tLocal >= 0 && tpSize > 0 && chunkSize > 0 && gateCap >= tLocal && oCap >= tLocal,
              "mega_post_sfa_gate invalid shape/capacity parameters");
  constexpr int64_t kMaxKernelValue = std::numeric_limits<uint32_t>::max();
  constexpr int64_t kTileElements = 2048;
  constexpr int64_t kMaxBlocks = 64;
  TORCH_CHECK(tpSize <= kMaxKernelValue && gateCap <= kMaxKernelValue &&
                  chunkSize <= kMaxKernelValue - (kTileElements - 1),
              "mega_post_sfa_gate shape exceeds kernel limits");
  const int64_t tilesPerRow = (chunkSize + kTileElements - 1) / kTileElements;
  // Each task counter advances by up to one full block count.
  TORCH_CHECK(oCap <= (kMaxKernelValue - kMaxBlocks) / tilesPerRow / tpSize,
              "mega_post_sfa_gate output shape exceeds kernel task limits");
  return tpSize * oCap * chunkSize;
}

Tensor megaPostSfaGate(const Tensor& attnOut, const Tensor& gateRaw, int64_t tLocal, int64_t tpSize, int64_t chunkSize,
                       int64_t gateCap, int64_t oCap) {
  TORCH_CHECK(attnOut.scalar_type() == at::kBFloat16 && gateRaw.scalar_type() == at::kBFloat16,
              "mega_post_sfa_gate requires bfloat16 tensors");
  TORCH_CHECK(attnOut.device().type() == c10::DeviceType::PrivateUse1 && attnOut.device() == gateRaw.device(),
              "mega_post_sfa_gate expects attention and gate on the same NPU device");
  const int64_t outputElements = checkedOutputElements(tLocal, tpSize, chunkSize, gateCap, oCap);
  TORCH_CHECK(tLocal <= attnOut.numel() / tpSize / chunkSize && gateCap <= gateRaw.numel() / tpSize / chunkSize,
              "mega_post_sfa_gate input buffers too small");

  c10_npu::NPUGuard guard(attnOut.device());
  Tensor attnContig = attnOut.contiguous();
  Tensor gateContig = gateRaw.contiguous();
  Tensor sendBuf = at::empty({outputElements}, attnOut.options());
  if (outputElements == 0) {
    return sendBuf;
  }

  auto stream = c10_npu::getCurrentNPUStream();

  const uint32_t tLocU = static_cast<uint32_t>(tLocal);
  const uint32_t tpU = static_cast<uint32_t>(tpSize);
  const uint32_t chunkU = static_cast<uint32_t>(chunkSize);
  const uint32_t gCapU = static_cast<uint32_t>(gateCap);
  const uint32_t oCapU = static_cast<uint32_t>(oCap);

  // Capture all Tensor handles by value so storage stays alive until PTA TASK_QUEUE launches kernel
  at_npu::native::OpCommand::RunOpApiV2("MegaPostSfaGate", [=]() -> int {
    return launch_mega_post_sfa_gate(stream.stream(false), attnContig.data_ptr(), gateContig.data_ptr(),
                                     sendBuf.data_ptr(), tLocU, tpU, chunkU, gCapU, oCapU);
  });
  return sendBuf;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def(
      "mega_post_sfa_gate(Tensor attn_out, Tensor gate_raw, int t_local, int tp_size, "
      "int chunk_size, int gate_cap, int o_cap) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) { m.impl("mega_post_sfa_gate", &megaPostSfaGate); }

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
  m.impl("mega_post_sfa_gate",
         [](const Tensor& attnOut, const Tensor&, int64_t tLocal, int64_t tpSize, int64_t chunkSize, int64_t gateCap,
            int64_t oCap) {
           return at::empty({checkedOutputElements(tLocal, tpSize, chunkSize, gateCap, oCap)}, attnOut.options());
         });
}
