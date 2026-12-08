#pragma once
namespace vllm_ascend {
inline void check_tensor_mul(const at::Tensor& x, const at::Tensor& y) {
    TORCH_CHECK(x.scalar_type() == y.scalar_type() &&
        (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf || x.scalar_type() == at::kFloat),
        "custom_tensor_mul requires matching BF16, FP16 or FP32 inputs");
    TORCH_CHECK(x.dim() <= 8 && x.is_contiguous() && y.is_contiguous(),
        "custom_tensor_mul requires contiguous inputs with rank <= 8");
    TORCH_CHECK(x.sizes() == y.sizes() || (x.dim() == 2 && y.dim() == 2 &&
        x.size(0) == y.size(0) && y.size(1) == 1 && x.size(1) > 0),
        "custom_tensor_mul supports equal shapes or x=[N,H], y=[N,1]");
}
at::Tensor custom_tensor_mul(const at::Tensor& x, const at::Tensor& y) {
    check_tensor_mul(x, y);
    TORCH_CHECK(x.is_privateuseone() && x.device() == y.device(), "custom_tensor_mul requires one NPU device");
    auto out = at::empty_like(x);
    if (out.numel() != 0) { EXEC_NPU_CMD(aclnnCustomTensorMul, x, y, out); }
    return out;
}
at::Tensor custom_tensor_mul_meta(const at::Tensor& x, const at::Tensor& y) {
    check_tensor_mul(x, y);
    return at::empty_symint(x.sym_sizes(), x.options().device(c10::kMeta));
}
}
