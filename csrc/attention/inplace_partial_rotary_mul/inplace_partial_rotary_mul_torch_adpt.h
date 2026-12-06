// SPDX-License-Identifier: Apache-2.0
#ifndef VLLM_ASCEND_INPLACE_PARTIAL_ROTARY_MUL_TORCH_ADPT_H
#define VLLM_ASCEND_INPLACE_PARTIAL_ROTARY_MUL_TORCH_ADPT_H

#include "aclnn_torch_adapter/cann_a3_b076.h"

namespace vllm_ascend::partial_rotary {

inline void *GetOfficialApi(const char *name)
{
    static auto *handle = OpenCannA3B076Library(GetTransformerOpApiLibName());
    return handle == nullptr ? nullptr : dlsym(handle, name);
}

inline bool CanUseOfficial(const at::Tensor &x, const at::Tensor &cos, const at::Tensor &sin, int64_t mode,
                           at::IntArrayRef slice, bool negate_sin)
{
    // B076 has a short ACLNN ABI: interleave only, same-dtype sin/cos and
    // no negate_sin. Restrict this migration to the validated 64-wide slice.
    constexpr int64_t kInterleave = 1;
    constexpr int64_t kRotaryWidth = 64;
    if (mode != kInterleave || negate_sin || slice.size() != 2 || slice[0] < 0 || slice[1] <= slice[0] ||
        slice[1] > x.size(3) ||
        slice[1] - slice[0] != kRotaryWidth || x.size(1) != 1 || x.numel() == 0 ||
        (x.scalar_type() != at::kHalf && x.scalar_type() != at::kBFloat16) ||
        cos.scalar_type() != x.scalar_type() || sin.scalar_type() != x.scalar_type() ||
        cos.device() != x.device() || sin.device() != x.device() || cos.dim() != 4 || sin.sizes() != cos.sizes() ||
        cos.size(0) != x.size(0) || cos.size(1) != 1 || cos.size(2) != 1 || cos.size(3) != kRotaryWidth ||
        !x.is_contiguous() || !cos.is_contiguous() || !sin.is_contiguous() ||
        !IsOpInputBaseFormat(x) || !IsOpInputBaseFormat(cos) || !IsOpInputBaseFormat(sin)) {
        return false;
    }
    static const bool has_official = GetOfficialApi("aclnnInplacePartialRotaryMulGetWorkspaceSize") != nullptr &&
        GetOfficialApi("aclnnInplacePartialRotaryMul") != nullptr;
    return has_official;
}

inline void Run(at::Tensor &x, const at::Tensor &cos, const at::Tensor &sin, int64_t mode, at::IntArrayRef slice,
                bool negate_sin)
{
    static const bool has_renamed_custom =
        GetCustomOpApiFuncAddr("aclnnVllmAscendInplacePartialRotaryMulGetWorkspaceSize") != nullptr &&
        GetCustomOpApiFuncAddr("aclnnVllmAscendInplacePartialRotaryMul") != nullptr;
    const bool is_b076 = IsCannA3B076();
    if (has_renamed_custom) {
        // An older vendor can still register the original GE type. Keep
        // dispatch on the custom provider if it is visible alongside the new one.
        static const bool has_old_custom =
            GetCustomOpApiFuncAddr("aclnnInplacePartialRotaryMulGetWorkspaceSize") != nullptr ||
            GetCustomOpApiFuncAddr("aclnnInplacePartialRotaryMul") != nullptr;
        if (is_b076 && !has_old_custom && CanUseOfficial(x, cos, sin, mode, slice, negate_sin)) {
            EXEC_NPU_CMD_WITH_RESOLVER(GetOfficialApi, aclnnInplacePartialRotaryMul, x, cos, sin, mode, slice);
            return;
        }
        EXEC_NPU_CMD_WITH_RESOLVER(GetCustomOpApiFuncAddr, aclnnVllmAscendInplacePartialRotaryMul,
                                   x, cos, sin, mode, slice, negate_sin);
        return;
    }
    if (is_b076) {
        // A rebuilt extension may load with an older custom package. Never
        // pass the long custom ABI into the same-named B076 official symbol.
        EXEC_NPU_CMD_WITH_RESOLVER(GetCustomOpApiFuncAddr, aclnnInplacePartialRotaryMul,
                                   x, cos, sin, mode, slice, negate_sin);
        return;
    }
    EXEC_NPU_CMD(aclnnInplacePartialRotaryMul, x, cos, sin, mode, slice, negate_sin);
}

}  // namespace vllm_ascend::partial_rotary

#endif
