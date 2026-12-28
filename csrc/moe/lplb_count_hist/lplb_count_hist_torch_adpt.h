// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host adapter of the LplbCountHist custom op: one 24-block launch whose
// private histograms merge atomically into the caller-owned ``hist`` buffer,
// which must arrive zeroed (the v5 map kernel pre-zeroes the alternate
// buffer at its tail).  Registration lives in csrc/torch_binding.cpp.

#include <ATen/ATen.h>
#include <cstdint>

#include "../lplb_common/lplb_torch_check.h"

namespace vllm_ascend {
namespace lplb {

void countHist(const at::Tensor& ids, const at::Tensor& hist, int64_t experts)
{
    CheckIds(ids);
    c10::OptionalDeviceGuard guard(ids.device());
    TORCH_CHECK(experts > 0 && experts <= 512 && experts % 8 == 0,
                "lplb_count_hist: invalid histogram width");
    CheckNpuInt32Contiguous(hist, "lplb_count_hist: hist");
    TORCH_CHECK(hist.dim() == 1 && hist.numel() == experts,
                "lplb_count_hist: hist must be 1-D with the expert width");
    EXEC_NPU_CMD(aclnnLplbCountHist, ids, experts, hist);
}

}  // namespace lplb
}  // namespace vllm_ascend
