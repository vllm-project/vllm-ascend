#pragma once
namespace vllm_ascend {
inline void check_scalar_add(const at::Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf ||
        x.scalar_type() == at::kFloat, "custom_scalar_add requires BF16, FP16 or FP32");
    TORCH_CHECK(x.dim() <= 8 && x.is_contiguous(), "custom_scalar_add requires contiguous rank <= 8");
}
at::Tensor custom_scalar_add(const at::Tensor& x, double value) {
    check_scalar_add(x);
    TORCH_CHECK(x.is_privateuseone(), "custom_scalar_add requires NPU input");
    // Match ACLNN Adds: its scalar is converted to the input dtype first.
    // Promotion inside the kernel must not retain additional scalar precision.
    if (x.scalar_type() == at::kBFloat16) {
        value = static_cast<float>(static_cast<c10::BFloat16>(static_cast<float>(value)));
    } else if (x.scalar_type() == at::kHalf) {
        value = static_cast<float>(static_cast<c10::Half>(static_cast<float>(value)));
    }
    auto out = at::empty_like(x);
    if (out.numel() != 0) { EXEC_NPU_CMD(aclnnCustomScalarAdd, x, value, out); }
    return out;
}
at::Tensor custom_scalar_add_meta(const at::Tensor& x, double value) {
    check_scalar_add(x);
    return at::empty_symint(x.sym_sizes(), x.options().device(c10::kMeta));
}
}
