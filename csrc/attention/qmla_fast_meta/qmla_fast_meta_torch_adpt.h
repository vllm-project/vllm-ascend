// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "schedule_shape.h"
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace qmla_meta {
using at::Tensor;

inline Tensor inferSchedule(const Tensor& lengths, const Tensor&, const c10::optional<Tensor>&, int64_t, bool)
{
    return at::empty({2, scheduleCols(lengths.numel())}, lengths.options().dtype(at::kInt));
}

inline void buildFastMetaOut(const Tensor& lengths, const Tensor& cu, const c10::optional<Tensor>& used,
                             int64_t heads, bool grouped, Tensor& out)
{
    TORCH_CHECK(out.device() == lengths.device() && out.scalar_type() == at::kInt && out.is_contiguous() &&
                out.sizes() == at::IntArrayRef({2, scheduleCols(lengths.numel())}), "invalid schedule output");
    c10_npu::NPUGuard guard(lengths.device());
    EXEC_NPU_CMD(aclnnQmlaFastMeta, lengths, cu, used, heads, grouped, out);
}

inline Tensor buildFastMeta(const Tensor& lengths, const Tensor& cu, const c10::optional<Tensor>& used,
                            int64_t heads, bool grouped)
{
    Tensor out = inferSchedule(lengths, cu, used, heads, grouped);
    buildFastMetaOut(lengths, cu, used, heads, grouped, out);
    return out;
}

inline void inferScheduleOut(const Tensor&, const Tensor&, const c10::optional<Tensor>&, int64_t, bool, Tensor&)
{
    // The caller owns the graph-stable output buffer.
}

}  // namespace qmla_meta
