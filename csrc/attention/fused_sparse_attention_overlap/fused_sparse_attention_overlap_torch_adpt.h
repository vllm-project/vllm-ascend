#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_TORCH_ADPT_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_TORCH_ADPT_H

#include <cmath>
#include <tuple>

namespace vllm_ascend {

inline std::tuple<at::Tensor, at::Tensor, at::Tensor>
npu_fused_sparse_attention_overlap_c8(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &sparse_indices,
    const at::Tensor &hisparse_host_cache, const at::Tensor &hisparse_plan,
    const at::Tensor &actual_seq_lengths_query, const at::Tensor &actual_seq_lengths_kv,
    double scale_value)
{
    constexpr int64_t query_width = 576;
    constexpr int64_t packed_width = 656;
    constexpr int64_t rope_width = 64;
    constexpr int64_t bitmap_suffix_width = 8;
    TORCH_CHECK(query.dim() == 3 && query.size(0) > 0 && query.size(1) > 0 && query.size(1) <= 64 &&
                query.size(2) == query_width && query.scalar_type() == at::kBFloat16 && query.is_contiguous() &&
                query.device().type() == c10::DeviceType::PrivateUse1,
                "HiSparse fused C8 requires contiguous NPU BF16 [queries, heads<=64, 576].");
    const auto cache_type = key.scalar_type();
    TORCH_CHECK(cache_type == at::kChar || cache_type == at::kFloat8_e4m3fn,
                "HiSparse fused C8 requires INT8 or FP8 E4M3FN cache rows.");
    for (const auto *cache : {&key, &hisparse_host_cache}) {
        TORCH_CHECK(cache->dim() == 3 && cache->size(0) > 0 && cache->size(0) <= INT32_MAX && cache->size(1) == 1 &&
                    cache->size(2) == packed_width && cache->scalar_type() == cache_type && cache->is_contiguous() &&
                    cache->device() == query.device(),
                    "HiSparse fused C8 requires matching contiguous [rows, 1, 656] cache tensors.");
    }
    TORCH_CHECK(sparse_indices.dim() == 3 && sparse_indices.size(0) == query.size(0) &&
                sparse_indices.size(1) == 1 && sparse_indices.size(2) > 0 && sparse_indices.size(2) <= 2048,
                "HiSparse fused C8 sparse indices must be [queries, 1, topk<=2048].");
    const int64_t topk = sparse_indices.size(2);
    TORCH_CHECK(topk % bitmap_suffix_width == 0, "HiSparse fused C8 topk must be a multiple of 8.");
    TORCH_CHECK(key.size(0) >= topk, "HiSparse fused C8 requires at least topk physical cache rows.");
    TORCH_CHECK(hisparse_plan.dim() == 3 && hisparse_plan.size(0) == query.size(0) && hisparse_plan.size(1) == 1 &&
                hisparse_plan.size(2) == topk + bitmap_suffix_width,
                "HiSparse fused C8 plan must be [queries, 1, topk+8].");
    TORCH_CHECK(actual_seq_lengths_query.sizes() == at::IntArrayRef{1} &&
                actual_seq_lengths_kv.sizes() == at::IntArrayRef{1},
                "HiSparse fused C8 uses one logical sequence for all physical indices.");
    for (const auto *metadata : {&sparse_indices, &hisparse_plan, &actual_seq_lengths_query, &actual_seq_lengths_kv}) {
        TORCH_CHECK(metadata->device() == query.device() && metadata->scalar_type() == at::kInt &&
                    metadata->is_contiguous(), "HiSparse fused C8 metadata must be contiguous NPU INT32.");
    }
    TORCH_CHECK(std::isfinite(scale_value) && scale_value > 0.0, "HiSparse fused C8 requires a positive scale.");

    auto out = at::empty({query.size(0), query.size(1), query_width - rope_width}, query.options());
    EXEC_NPU_CMD(aclnnFusedSparseAttentionOverlapC8, query, key, sparse_indices, hisparse_host_cache, hisparse_plan,
                 actual_seq_lengths_query, actual_seq_lengths_kv, scale_value, out);
    // Preserve the existing Torch tuple without requesting optional softmax statistics.
    auto stats = query.options().dtype(at::kFloat);
    return {out, at::empty({0}, stats), at::empty({0}, stats)};
}

} // namespace vllm_ascend
#endif
