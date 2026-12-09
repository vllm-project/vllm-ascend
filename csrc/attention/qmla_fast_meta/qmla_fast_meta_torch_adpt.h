// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "schedule_shape.h"
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace qmla_meta {
using at::Tensor;

template <bool GroupRequests>
void buildFastMetaOut(const Tensor& lengths, const Tensor& cu, const c10::optional<Tensor>& used,
                      int64_t heads, Tensor& out)
{
    TORCH_CHECK(out.device() == lengths.device() && out.scalar_type() == at::kInt && out.is_contiguous() &&
                out.sizes() == at::IntArrayRef({2, scheduleCols(lengths.numel())}), "invalid schedule output");
    c10_npu::NPUGuard guard(lengths.device());
    const bool grouped = GroupRequests;
    EXEC_NPU_CMD(aclnnQmlaFastMeta, lengths, cu, used, heads, grouped, out);
}

template <bool GroupRequests>
Tensor buildFastMeta(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads)
{
    Tensor out = at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
    buildFastMetaOut<GroupRequests>(lengths, cu, used, heads, out);
    return out;
}

inline Tensor inferSchedule(const Tensor& lengths, const Tensor&, const c10::optional<Tensor>&, int64_t)
{
    return at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
}

inline void inferScheduleOut(const Tensor&, const Tensor&, const c10::optional<Tensor>&, int64_t, Tensor&)
{
    // The caller owns the graph-stable output buffer.
}

}  // namespace qmla_meta
