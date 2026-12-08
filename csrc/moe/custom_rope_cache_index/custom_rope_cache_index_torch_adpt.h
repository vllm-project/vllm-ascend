#pragma once
namespace vllm_ascend {
inline void check_rope_cache_index(const at::Tensor& x,const at::Tensor& positions) {
    TORCH_CHECK(x.dim()==2 && x.size(0)>0 && x.size(1)>0 && x.size(1)<=4096 && x.is_contiguous(),
                "custom_rope_cache_index requires contiguous [vocabulary,width] cache, 0<width<=4096");
    TORCH_CHECK(x.scalar_type()==at::kBFloat16 || x.scalar_type()==at::kHalf || x.scalar_type()==at::kFloat,
                "custom_rope_cache_index requires BF16, FP16 or FP32 cache");
    TORCH_CHECK(positions.dim()==2 && positions.scalar_type()==at::kLong && positions.is_contiguous(),
                "custom_rope_cache_index requires contiguous 2D INT64 positions");
    TORCH_CHECK(x.device()==positions.device(),"cache and positions must be on the same device");
}
at::Tensor custom_rope_cache_index(const at::Tensor& x,const at::Tensor& positions) {
    check_rope_cache_index(x,positions);
    TORCH_CHECK(x.is_privateuseone(),"custom_rope_cache_index requires NPU tensors");
    auto out=at::empty({positions.size(0),positions.size(1),x.size(1)},x.options());
    if (out.numel()!=0) { EXEC_NPU_CMD(aclnnCustomRopeCacheIndex,x,positions,out); }
    return out;
}
at::Tensor custom_rope_cache_index_meta(const at::Tensor& x,const at::Tensor& positions) {
    check_rope_cache_index(x,positions);
    return at::empty_symint({positions.sym_size(0),positions.sym_size(1),x.sym_size(1)},x.options().device(c10::kMeta));
}
}
