// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../../aclnn_torch_adapter/op_api_common.h"
#include <acl/acl_rt.h>
#include <algorithm>
#include <limits>
#include <torch_npu/csrc/core/npu/NPUGuard.h>

namespace vllm_ascend {
inline int64_t checkedSfaGateOutputElements(int64_t tLocal, int64_t tpSize, int64_t chunkSize, int64_t gateCap, int64_t oCap) {
  TORCH_CHECK(tLocal >= 0 && tpSize > 0 && chunkSize > 0 && gateCap >= tLocal && oCap >= tLocal,
              "mega_post_sfa_gate invalid shape/capacity parameters");
  constexpr int64_t kMaxKernelValue = std::numeric_limits<uint32_t>::max();
  constexpr int64_t kTileElements = 2048;
  TORCH_CHECK(tpSize <= kMaxKernelValue && gateCap <= kMaxKernelValue &&
                  chunkSize <= kMaxKernelValue - (kTileElements - 1),
              "mega_post_sfa_gate shape exceeds kernel limits");
  const int64_t tilesPerRow = (chunkSize + kTileElements - 1) / kTileElements;
  TORCH_CHECK(oCap <= kMaxKernelValue / tilesPerRow / tpSize,
              "mega_post_sfa_gate output shape exceeds kernel task limits");
  return tpSize * oCap * chunkSize;
}

inline at::Tensor megaPostSfaGate(const at::Tensor& attnOut, const at::Tensor& gateRaw, int64_t tLocal, int64_t tpSize, int64_t chunkSize,
                       int64_t gateCap, int64_t oCap) {
  TORCH_CHECK(attnOut.scalar_type() == at::kBFloat16 && gateRaw.scalar_type() == at::kBFloat16,
              "mega_post_sfa_gate requires bfloat16 tensors");
  TORCH_CHECK(attnOut.device().type() == c10::DeviceType::PrivateUse1 && attnOut.device() == gateRaw.device(),
              "mega_post_sfa_gate expects attention and gate on the same NPU device");
  const int64_t outputElements = checkedSfaGateOutputElements(tLocal, tpSize, chunkSize, gateCap, oCap);
  TORCH_CHECK(tLocal <= attnOut.numel() / tpSize / chunkSize && gateCap <= gateRaw.numel() / tpSize / chunkSize,
              "mega_post_sfa_gate input buffers too small");

  c10_npu::NPUGuard guard(attnOut.device());
  at::Tensor attnContig = attnOut.contiguous();
  at::Tensor gateContig = gateRaw.contiguous();
  at::Tensor sendBuf = at::empty({outputElements}, attnOut.options());
  if (outputElements == 0) {
    return sendBuf;
  }

  uint32_t vectorCores = 0;
  const auto status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &vectorCores);
  TORCH_CHECK(status == ACL_SUCCESS && vectorCores > 0, "Could not query available AIV cores: ", status);
  const int64_t availableAiv = vectorCores;
  const int64_t rows = tpSize * oCap;
  const int64_t tilesPerRow = (chunkSize + 2047) / 2048;
  TORCH_CHECK(rows * tilesPerRow <= std::numeric_limits<uint32_t>::max() - std::min(rows, availableAiv),
              "mega_post_sfa_gate task counter exceeds kernel limits");
  EXEC_NPU_CMD(aclnnMegaPostSfaGate, attnContig, gateContig, tLocal, tpSize, chunkSize, gateCap, oCap, availableAiv,
               sendBuf);
  return sendBuf;
}

inline at::Tensor megaPostSfaGateMeta(const at::Tensor& attnOut, const at::Tensor&, int64_t tLocal,
                                     int64_t tpSize, int64_t chunkSize, int64_t gateCap, int64_t oCap) {
  return at::empty({checkedSfaGateOutputElements(tLocal, tpSize, chunkSize, gateCap, oCap)}, attnOut.options());
}
}  // namespace vllm_ascend
