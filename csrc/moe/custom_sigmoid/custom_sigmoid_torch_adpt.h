#pragma once
namespace vllm_ascend {
inline void check_sigmoid(const at::Tensor& x) {
    TORCH_CHECK((x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat), "custom_sigmoid requires BF16, FP16 or FP32");
    TORCH_CHECK(x.dim() <= 8 && x.is_contiguous(), "custom_sigmoid requires contiguous rank <= 8");
}
at::Tensor custom_sigmoid(const at::Tensor& x) {
    check_sigmoid(x);
    TORCH_CHECK(x.is_privateuseone(), "custom_sigmoid requires NPU input");
    auto out = at::empty_like(x);
    if (out.numel() != 0) { EXEC_NPU_CMD(aclnnCustomSigmoid, x, out); }
    return out;
}
at::Tensor custom_sigmoid_meta(const at::Tensor& x) {
    check_sigmoid(x);
    return at::empty_symint(x.sym_sizes(), x.options().device(c10::kMeta));
}
}
