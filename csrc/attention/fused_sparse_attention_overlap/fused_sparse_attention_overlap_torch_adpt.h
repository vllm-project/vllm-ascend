#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_TORCH_ADPT_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_TORCH_ADPT_H

#include <cmath>
#include <string>
#include <vector>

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

inline void CheckPositiveShape(const at::Tensor &tensor, const char *name)
{
    for (size_t i = 0; i < tensor.sizes().size(); i++) {
        TORCH_CHECK(tensor.size(i) > 0, "All values within ", name, "'s shape should be greater than 0, but shape[",
                    i, "] is ", tensor.size(i));
    }
}

inline c10::optional<at::Tensor> MaybeQueryRope(const at::Tensor &query_rope)
{
    if (!query_rope.defined() || query_rope.numel() == 0) {
        return c10::nullopt;
    }
    return query_rope;
}

inline at::Tensor ConstructSelectionKvActualSeq(const at::Tensor &selection_kv_block_table,
                                                const at::Tensor &selection_topk_indices)
{
    std::vector<int64_t> actual_seq_shape = {selection_kv_block_table.size(0)};
    return at::empty(actual_seq_shape, selection_topk_indices.options().dtype(at::kInt));
}

inline at::Tensor ConstructSelectionKvActualSeqForSideEffect(const at::Tensor &selection_kv_block_table,
                                                             const at::Tensor &selection_kv_block_status,
                                                             const at::Tensor &selection_topk_indices)
{
    int64_t topk = selection_topk_indices.size(selection_topk_indices.dim() - 1);
    if (selection_kv_block_table.size(0) == 1 &&
        selection_kv_block_status.is_contiguous() &&
        selection_kv_block_status.dim() > 0 &&
        selection_kv_block_status.numel() ==
            selection_kv_block_status.size(selection_kv_block_status.dim() - 1) &&
        selection_kv_block_status.size(selection_kv_block_status.dim() - 1) > topk) {
        int64_t status_stride =
            selection_kv_block_status.size(selection_kv_block_status.dim() - 1);
        return selection_kv_block_status.view({1, status_stride}).select(1, topk);
    }
    return ConstructSelectionKvActualSeq(selection_kv_block_table, selection_topk_indices);
}

inline int64_t GetSelectionTopkHeadNum(const at::Tensor &selection_topk_indices)
{
    TORCH_CHECK(selection_topk_indices.dim() == 3 || selection_topk_indices.dim() == 4,
                "selection_topk_indices dim should be 3 or 4, but got ",
                selection_topk_indices.dim());
    return selection_topk_indices.size(selection_topk_indices.dim() - 2);
}

inline at::Tensor FlattenTopkIndicesForSfa(const at::Tensor &selection_topk_indices,
                                           int64_t bsz_seq,
                                           int64_t sparse_head_num)
{
    int64_t topk = selection_topk_indices.size(selection_topk_indices.dim() - 1);
    if (selection_topk_indices.dim() == 4) {
        if (selection_topk_indices.is_contiguous()) {
            return selection_topk_indices.view({bsz_seq, sparse_head_num, topk});
        }
        return selection_topk_indices.contiguous().view({bsz_seq, sparse_head_num, topk});
    }
    if (selection_topk_indices.is_contiguous()) {
        return selection_topk_indices;
    }
    return selection_topk_indices.contiguous();
}

inline at::Tensor BuildActualSeqQueryForSfa(const at::Tensor &full_q_actual_seq,
                                            int64_t bsz_seq,
                                            const at::Tensor &like_tensor)
{
    if (full_q_actual_seq.defined() &&
        full_q_actual_seq.numel() == bsz_seq &&
        full_q_actual_seq.is_contiguous()) {
        return full_q_actual_seq;
    }
    return at::ones({bsz_seq}, like_tensor.options());
}

inline at::Tensor RunFusedSparseAttentionOverlapSideEffectImpl(
    const at::Tensor &query_nope,
    const at::Tensor &query_rope,
    const at::Tensor &selection_k_rope,
    const at::Tensor &selection_kv_cache,
    const at::Tensor &selection_kv_block_table,
    const at::Tensor &selection_kv_block_status,
    const at::Tensor &selection_membership_map,
    const at::Tensor &selection_topk_indices,
    const at::Tensor &full_k_rope,
    const at::Tensor &full_kv_cache,
    const at::Tensor &full_kv_block_table,
    const at::Tensor &full_kv_actual_seq,
    const at::Tensor &full_q_actual_seq,
    double scale_value,
    int64_t sparse_block_size,
    int64_t selection_topk_block_size,
    const std::string &layout_query_str,
    const std::string &layout_kv_str,
    int64_t sparse_mode)
{
    TORCH_CHECK(selection_topk_block_size == 1,
                "fused sparse attention overlap standalone side-effect path requires selection_topk_block_size=1, "
                "but got ", selection_topk_block_size);
    CheckPositiveShape(query_nope, "query_nope");
    int64_t bsz_seq = query_nope.size(0);
    int64_t sparse_head_num = GetSelectionTopkHeadNum(selection_topk_indices);
    int64_t kv_cache_dim = full_kv_cache.size(full_kv_cache.dim() - 1);
    TORCH_CHECK(query_nope.size(query_nope.dim() - 1) == kv_cache_dim,
                "query_nope last dim should equal full_kv_cache last dim, but got ",
                query_nope.size(query_nope.dim() - 1), " and ", kv_cache_dim);

    at::Tensor selection_kv_actual_seq = ConstructSelectionKvActualSeqForSideEffect(
        selection_kv_block_table, selection_kv_block_status, selection_topk_indices);
    at::Tensor sparse_indices = FlattenTopkIndicesForSfa(
        selection_topk_indices, bsz_seq, sparse_head_num);
    at::Tensor key = full_kv_cache.unsqueeze(2);
    at::Tensor value = key;
    at::Tensor actual_seq_query = BuildActualSeqQueryForSfa(full_q_actual_seq, bsz_seq, selection_topk_indices);
    at::Tensor actual_seq_kv = full_kv_actual_seq.contiguous();
    at::Tensor sfa_output = at::empty(query_nope.sizes(), query_nope.options().dtype(query_nope.dtype()));

    c10::optional<at::Tensor> block_table_opt = full_kv_block_table;
    c10::optional<at::Tensor> actual_seq_query_opt = actual_seq_query;
    c10::optional<at::Tensor> actual_seq_kv_opt = actual_seq_kv;
    c10::optional<at::Tensor> query_rope_opt = MaybeQueryRope(query_rope);
    c10::optional<at::Tensor> key_rope_opt = c10::nullopt;
    if (query_rope_opt.has_value()) {
        key_rope_opt = full_k_rope.unsqueeze(2);
    }

    char *layout_query_ptr = const_cast<char *>(layout_query_str.c_str());
    char *layout_kv_ptr = const_cast<char *>(layout_kv_str.c_str());
    EXEC_NPU_CMD(aclnnFusedSparseAttentionOverlap,
                 query_nope,
                 key,
                 value,
                 sparse_indices,
                 block_table_opt,
                 actual_seq_query_opt,
                 actual_seq_kv_opt,
                 query_rope_opt,
                 key_rope_opt,
                 selection_k_rope,
                 selection_kv_cache,
                 selection_kv_block_table,
                 selection_kv_block_status,
                 selection_membership_map,
                 scale_value,
                 sparse_block_size,
                 layout_query_ptr,
                 layout_kv_ptr,
                 sparse_mode,
                 sfa_output,
                 selection_kv_actual_seq);

    return sfa_output;
}

inline at::Tensor RunFusedSparseAttentionOverlapSideEffect(
    const at::Tensor &query,
    const at::Tensor &selection_k_rope,
    const at::Tensor &selection_kv_cache,
    const at::Tensor &selection_kv_block_table,
    const at::Tensor &selection_kv_block_status,
    const at::Tensor &selection_membership_map,
    const at::Tensor &selection_topk_indices,
    const at::Tensor &full_k_rope,
    const at::Tensor &full_kv_cache,
    const at::Tensor &full_kv_block_table,
    const at::Tensor &full_kv_actual_seq,
    const at::Tensor &full_q_actual_seq,
    double scale_value,
    int64_t sparse_block_size,
    int64_t selection_topk_block_size,
    const std::string &layout_query_str,
    const std::string &layout_kv_str,
    int64_t sparse_mode)
{
    CheckPositiveShape(query, "query");
    int64_t last_dim = query.dim() - 1;
    int64_t query_dim = query.size(last_dim);
    int64_t kv_cache_dim = full_kv_cache.size(full_kv_cache.dim() - 1);
    int64_t k_rope_dim = full_k_rope.defined() && full_k_rope.numel() > 0
                             ? full_k_rope.size(full_k_rope.dim() - 1)
                             : 0;
    TORCH_CHECK(query_dim >= kv_cache_dim,
                "query last dim should be >= full_kv_cache last dim, but got ", query_dim, " and ", kv_cache_dim);
    at::Tensor query_nope = query.slice(last_dim, 0, kv_cache_dim);
    at::Tensor query_rope = (k_rope_dim > 0 && query_dim >= kv_cache_dim + k_rope_dim)
                                ? query.slice(last_dim, kv_cache_dim, kv_cache_dim + k_rope_dim)
                                : at::Tensor();
    at::Tensor sfa_output = RunFusedSparseAttentionOverlapSideEffectImpl(
        query_nope,
        query_rope,
        selection_k_rope,
        selection_kv_cache,
        selection_kv_block_table,
        selection_kv_block_status,
        selection_membership_map,
        selection_topk_indices,
        full_k_rope,
        full_kv_cache,
        full_kv_block_table,
        full_kv_actual_seq,
        full_q_actual_seq,
        scale_value,
        sparse_block_size,
        selection_topk_block_size,
        layout_query_str,
        layout_kv_str,
        sparse_mode);

    return sfa_output;
}

inline at::Tensor npu_fused_sparse_attention_overlap(
    const at::Tensor &query,
    const at::Tensor &selection_k_rope,
    const at::Tensor &selection_kv_cache,
    const at::Tensor &selection_kv_block_table,
    const at::Tensor &selection_kv_block_status,
    const at::Tensor &selection_membership_map,
    const at::Tensor &selection_topk_indices,
    const at::Tensor &full_k_rope,
    const at::Tensor &full_kv_cache,
    const at::Tensor &full_kv_block_table,
    const at::Tensor &full_kv_actual_seq,
    const at::Tensor &full_q_actual_seq,
    double scale_value,
    int64_t sparse_block_size,
    int64_t selection_topk_block_size,
    c10::string_view layout_query,
    c10::string_view layout_kv,
    int64_t sparse_mode)
{
    return RunFusedSparseAttentionOverlapSideEffect(
        query,
        selection_k_rope,
        selection_kv_cache,
        selection_kv_block_table,
        selection_kv_block_status,
        selection_membership_map,
        selection_topk_indices,
        full_k_rope,
        full_kv_cache,
        full_kv_block_table,
        full_kv_actual_seq,
        full_q_actual_seq,
        scale_value,
        sparse_block_size,
        selection_topk_block_size,
        std::string(layout_query),
        std::string(layout_kv),
        sparse_mode);
}

inline at::Tensor npu_fused_sparse_attention_overlap_split_query(
    const at::Tensor &query,
    const at::Tensor &selection_k_rope,
    const at::Tensor &selection_kv_cache,
    const at::Tensor &selection_kv_block_table,
    const at::Tensor &selection_kv_block_status,
    const at::Tensor &selection_membership_map,
    const at::Tensor &selection_topk_indices,
    const at::Tensor &full_k_rope,
    const at::Tensor &full_kv_cache,
    const at::Tensor &full_kv_block_table,
    const at::Tensor &full_kv_actual_seq,
    const at::Tensor &full_q_actual_seq,
    double scale_value,
    int64_t sparse_block_size,
    int64_t selection_topk_block_size,
    const at::Tensor &query_rope,
    c10::string_view layout_query,
    c10::string_view layout_kv,
    int64_t sparse_mode)
{
    TORCH_CHECK(query.is_privateuseone() && query_rope.device() == query.device(),
                "query and query_rope must reside on the same NPU device");

    return RunFusedSparseAttentionOverlapSideEffectImpl(
        query,
        query_rope,
        selection_k_rope,
        selection_kv_cache,
        selection_kv_block_table,
        selection_kv_block_status,
        selection_membership_map,
        selection_topk_indices,
        full_k_rope,
        full_kv_cache,
        full_kv_block_table,
        full_kv_actual_seq,
        full_q_actual_seq,
        scale_value,
        sparse_block_size,
        selection_topk_block_size,
        std::string(layout_query),
        std::string(layout_kv),
        sparse_mode);
}

} // namespace vllm_ascend
#endif
