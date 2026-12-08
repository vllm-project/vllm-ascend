#pragma once
namespace vllm_ascend {
inline void check_index_slice(const at::Tensor& x) {
    TORCH_CHECK((x.scalar_type() == at::kLong || x.scalar_type() == at::kInt) && x.dim() == 2 && x.stride(1) == 1 && x.stride(0) >= 0,
                "custom_index_slice requires a 2D INT32/INT64 tensor with unit column stride");
}
at::Tensor custom_index_slice(const at::Tensor& x) {
    check_index_slice(x);
    TORCH_CHECK(x.is_privateuseone(), "custom_index_slice requires NPU input");
    auto out = at::empty(x.sizes(), x.options());
    if (out.numel() != 0) {
        const int64_t capacity = static_cast<int64_t>(x.storage().nbytes() / x.element_size());
        auto base = x.as_strided({capacity}, {1}, 0);
        const int64_t rows = x.size(0), cols = x.size(1), stride = x.stride(0), offset = x.storage_offset();
        EXEC_NPU_CMD(aclnnCustomIndexSlice, base, rows, cols, stride, offset, out);
    }
    return out;
}
at::Tensor custom_index_slice_meta(const at::Tensor& x) {
    check_index_slice(x);
    return at::empty_symint(x.sym_sizes(), x.options().device(c10::kMeta));
}
}
