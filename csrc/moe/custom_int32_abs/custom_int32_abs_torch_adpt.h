#pragma once
namespace vllm_ascend {
inline void check_int32_abs(const at::Tensor& x) {
    TORCH_CHECK(x.scalar_type() == at::kInt, "custom_int32_abs requires INT32");
    TORCH_CHECK(x.dim() <= 8 && x.is_contiguous(), "custom_int32_abs requires contiguous rank <= 8");
}
at::Tensor custom_int32_abs(const at::Tensor& x) {
    check_int32_abs(x);
    TORCH_CHECK(x.is_privateuseone(), "custom_int32_abs requires NPU input");
    auto out = at::empty_like(x);
    if (out.numel() != 0) { EXEC_NPU_CMD(aclnnCustomInt32Abs, x, out); }
    return out;
}
at::Tensor custom_int32_abs_meta(const at::Tensor& x) {
    check_int32_abs(x);
    return at::empty_symint(x.sym_sizes(), x.options().device(c10::kMeta));
}
}
