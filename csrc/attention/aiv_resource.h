// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>
#include <acl/acl_rt.h>

namespace vllm_ascend {
inline int64_t getAvailableAivCores() {
  uint32_t cores = 0;
  const auto status = aclrtGetResInCurrentThread(ACL_RT_DEV_RES_VECTOR_CORE, &cores);
  TORCH_CHECK(status == ACL_SUCCESS && cores > 0, "Could not query available AIV cores: ", status);
  return cores;
}
}  // namespace vllm_ascend
