// SPDX-License-Identifier: Apache-2.0
#pragma once

// Host adapter of the LplbReliefSolveMulti + LplbRouteMapMultiHist op pair
// (the v5 relief finish).  ``weights`` is caller-owned persistent storage;
// only ``out`` is allocated per call.  The map kernel's tail zero-fills the
// distinct ``hist_zero`` buffer for the next count launch, and ``meta``
// (int32[4]) carries the active geometry to the solve kernel.
// Registration lives in csrc/torch_binding.cpp.

#include <ATen/ATen.h>
#include <cstdint>

#include "../lplb_common/lplb_torch_check.h"

namespace vllm_ascend {
namespace lplb {

at::Tensor ReliefFinishV5Npu(
    const at::Tensor& ids, const at::Tensor& hist, const at::Tensor& hist_zero,
    const at::Tensor& table, const at::Tensor& plan, const at::Tensor& weights,
    const at::Tensor& avail, int64_t ep_size, int64_t n_weights, int64_t entries,
    int64_t moves, int64_t passes, const at::Tensor& meta)
{
    CheckNpuInt32Contiguous(hist, "lplb_relief_finish_v5: hist");
    CheckNpuInt32Contiguous(hist_zero, "lplb_relief_finish_v5: hist_zero");
    CheckNpuInt32Contiguous(plan, "lplb_relief_finish_v5: plan");
    CheckNpuInt32Contiguous(avail, "lplb_relief_finish_v5: avail");
    CheckNpuInt32Contiguous(ids, "lplb_relief_finish_v5: ids");
    CheckNpuInt32Contiguous(table, "lplb_relief_finish_v5: table");
    CheckNpuInt32Contiguous(meta, "lplb_relief_finish_v5: meta");
    TORCH_CHECK(weights.is_contiguous() && weights.scalar_type() == at::kFloat &&
                    weights.numel() == n_weights && weights.device() == hist.device(),
                "lplb_relief_finish_v5: weights must be contiguous float32[n_weights]");
    TORCH_CHECK(hist.dim() == 1 && plan.dim() == 1 && avail.numel() == 1,
                "lplb_relief_finish_v5: hist/plan must be 1-D and avail one element");
    const int64_t e = hist.numel();
    TORCH_CHECK(hist_zero.numel() == e && hist_zero.data_ptr() != hist.data_ptr(),
                "lplb_relief_finish_v5: hist_zero must be a distinct same-width buffer");
    TORCH_CHECK(meta.dim() == 1 && meta.numel() >= 4 && meta.device() == hist.device(),
                "lplb_relief_finish_v5: meta must be 1-D NPU int32 with >= 4 elements");

    const c10::OptionalDeviceGuard guard(hist.device());
    auto out = at::empty_like(ids);
    EXEC_NPU_CMD(aclnnLplbReliefSolveMulti, hist, plan, meta, ep_size, e, entries, moves,
                 n_weights, passes, weights, avail);
    EXEC_NPU_CMD(aclnnLplbRouteMapMultiHist, ids, hist, table, weights, hist_zero, e, n_weights,
                 out);
    return out;
}

}  // namespace lplb
}  // namespace vllm_ascend
