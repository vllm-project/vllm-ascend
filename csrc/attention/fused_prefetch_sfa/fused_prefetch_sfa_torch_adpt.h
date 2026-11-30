// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

// Expand the generated ACLNN name before EXEC_NPU_CMD stringizes it for dlsym.
#define EXEC_FUSED_PREFETCH_SFA(symbol, ...) EXEC_NPU_CMD(symbol, __VA_ARGS__)
#ifdef FUSED_PREFETCH_SFA_EXPLICIT_REF
#define FUSED_PREFETCH_HOT_OUTPUT , hot
#else
#define FUSED_PREFETCH_HOT_OUTPUT
#endif

namespace vllm_ascend {

// The public surface is deliberately limited to the packed C8 TND decode
// configuration used by HiSparse. Other SFA layouts use their original op.
inline at::Tensor fused_prefetch_sfa_meta(
    const at::Tensor& q, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    double, int64_t, int64_t, int64_t, int64_t, int64_t)
{
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 576, "Expected packed TND query with 576 features");
    return at::empty({q.size(0), q.size(1), 512}, q.options());
}

inline at::Tensor fused_prefetch_sfa(
    const at::Tensor& q, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& q_lengths, const at::Tensor& kv_lengths, const at::Tensor& host,
    const at::Tensor& hot, const at::Tensor& source, const at::Tensor& dest, const at::Tensor& counts,
    double scale, int64_t mapped_address, int64_t hot_rows, int64_t hot_block,
    int64_t hot_stride_bytes, int64_t prefetch_cube_groups)
{
    TORCH_CHECK(q.device().type() == c10::DeviceType::PrivateUse1, "Expected NPU inputs");
    for (const at::Tensor* tensor : {&q, &kv, &indices, &q_lengths, &kv_lengths, &hot, &source, &dest, &counts}) {
        TORCH_CHECK(tensor->device() == q.device() && tensor->is_contiguous(), "Expected dense same-device tensors");
    }
    TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == 576 &&
                q.size(1) >= 1 && q.size(1) <= 64 && q.size(0) > 0 && q.size(0) <= 1024,
                "Expected BF16 packed TND query (1..1024 rows, 1..64 heads)");
    TORCH_CHECK(kv.scalar_type() == at::ScalarType::Float8_e4m3fn && kv.dim() == 3 &&
                kv.size(1) == 1 && kv.size(2) == 656 && kv.size(0) > 0 && kv.size(0) < INT32_MAX,
                "Expected a packed E4M3FN [rows, 1, 656] KV view");
    TORCH_CHECK(indices.dim() == 3 && indices.size(0) == q.size(0) && indices.size(1) == 1 &&
                indices.scalar_type() == at::kInt && indices.size(2) > 0 &&
                indices.size(2) <= INT32_MAX && indices.size(2) % 128 == 0, "Invalid sparse indices");
    TORCH_CHECK(q_lengths.scalar_type() == at::kInt && q_lengths.dim() == 1 && q_lengths.numel() == 1 &&
                kv_lengths.scalar_type() == at::kInt && kv_lengths.dim() == 1 && kv_lengths.numel() == 1,
                "Expected single-segment device length tensors");
    TORCH_CHECK(std::isfinite(scale) && scale > 0, "Invalid attention scale");
    TORCH_CHECK(prefetch_cube_groups == 4,
                "FusedPrefetchSFA uses 4 MIX pairs (8 AIVs) for local prefetch");
    TORCH_CHECK(host.device().is_cpu() && host.dim() == 2 && host.is_contiguous() &&
                host.size(1) * host.element_size() == 656 && host.size(0) > 0 &&
                host.size(0) <= UINT32_MAX && mapped_address != 0,
                "Expected a live mapped host pool with 656-byte rows");
    TORCH_CHECK(hot.scalar_type() == at::kByte && hot.dim() == 1 && hot_rows > 0 && hot_rows <= UINT32_MAX &&
                hot_block > 0 && hot_block <= hot_rows && hot_rows % hot_block == 0 &&
                hot_stride_bytes >= 656 * hot_block, "Invalid destination page geometry");
    const int64_t pages = hot_rows / hot_block;
    TORCH_CHECK(hot.numel() >= 656 * hot_block &&
                (pages == 1 || (hot.numel() - 656 * hot_block) / hot_stride_bytes >= pages - 1),
                "Prefetch span exceeds the registered destination");
    TORCH_CHECK(source.dim() == 2 && source.size(0) == q.size(0) && source.size(1) == indices.size(2) &&
                dest.sizes() == source.sizes() && counts.dim() == 1 && counts.size(0) == source.size(0) &&
                source.scalar_type() == at::kInt && dest.scalar_type() == at::kInt && counts.scalar_type() == at::kInt,
                "Expected compact [rows, topk] plans and [rows] counts");

    auto outputs = construct_kv_quant_sparse_flash_attention_vllm_output_tensor(q, kv, "TND", "TND", 64, false);
    at::Tensor out = std::get<0>(outputs);
    at::Tensor softmax_max = std::get<1>(outputs);
    at::Tensor softmax_sum = std::get<2>(outputs);
    const c10::optional<at::Tensor> none;
    std::string q_layout_string("TND"), kv_layout_string("TND");
    char* layout_q = const_cast<char*>(q_layout_string.c_str());
    char* layout_kv = const_cast<char*>(kv_layout_string.c_str());
    constexpr auto window = std::numeric_limits<int64_t>::max();
    // EXEC_NPU_CMD forwards these arguments to ConvertTypes(Ts&...).
    constexpr int64_t kv_quant_mode = 2;
    constexpr int64_t sparse_block_size = 1;
    constexpr int64_t sparse_mode = 0;
    constexpr int64_t attention_mode = 2;
    constexpr int64_t quant_scale_repo_mode = 1;
    constexpr int64_t tile_size = 128;
    constexpr int64_t rope_head_dim = 64;
    constexpr bool return_softmax_lse = false;
    const int64_t host_rows = host.size(0);
    // Both ACLNN ref conventions update the same prefetch_hot storage.
    EXEC_FUSED_PREFETCH_SFA(FUSED_PREFETCH_SFA_API_NAME,
                 q, kv, kv, indices, none, none, none, q_lengths, kv_lengths,
                 hot, source, dest, counts,
                 scale, kv_quant_mode, kv_quant_mode, sparse_block_size, layout_q, layout_kv,
                 sparse_mode, window, window, attention_mode, quant_scale_repo_mode, tile_size, rope_head_dim, return_softmax_lse,
                 mapped_address, host_rows, hot_rows, hot_block, hot_stride_bytes, prefetch_cube_groups,
                 out, softmax_max, softmax_sum FUSED_PREFETCH_HOT_OUTPUT);
    return out;
}

}  // namespace vllm_ascend

#undef FUSED_PREFETCH_HOT_OUTPUT
#undef EXEC_FUSED_PREFETCH_SFA
