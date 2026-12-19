// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/ATen.h>

namespace vllm_ascend::hisparse {
inline at::Tensor ordered_indexer_bf16(
    const at::Tensor& query, const at::Tensor& key, const at::Tensor& weights, const at::Tensor& starts,
    const at::Tensor& lengths, const at::Tensor& pages, const at::Tensor& metadata, int64_t width)
{
    constexpr int64_t topk = 2048;
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && key.scalar_type() == at::kBFloat16 &&
                weights.scalar_type() == at::kFloat, "Ordered BF16 indexer requires BF16 Q/K and FP32 weights");
    TORCH_CHECK(query.dim() == 3 && query.size(1) == 32 && query.size(2) == 128 &&
                key.dim() == 4 && key.size(1) == 128 && key.size(2) == 1 && key.size(3) == 128 &&
                weights.dim() == 2 && weights.size(0) == query.size(0) && weights.size(1) == query.size(1),
                "Expected 32 query heads, a single key head, 128-token pages and head dimension 128");
    TORCH_CHECK(starts.numel() == lengths.numel() + 1 && metadata.numel() == 1024 &&
                pages.dim() == 2 && pages.size(0) == lengths.numel() && width >= 1 && width <= 8,
                "Invalid ordered BF16 decode metadata");
    for (const auto* input : {&starts, &lengths, &pages, &metadata}) {
        TORCH_CHECK(input->scalar_type() == at::kInt && input->device() == query.device(),
                    "Expected int32 metadata on query device");
    }
    auto indices = at::empty({query.size(0), 1, topk}, query.options().dtype(at::kInt));
    auto values = at::empty({0}, weights.options());
    const at::Tensor empty;
    char query_layout[] = "TND";
    char key_layout[] = "PA_BBND";
    char* q_layout = query_layout;
    char* k_layout = key_layout;
    const int64_t mask = 3, ratio = 1, return_values = 0;
    EXEC_NPU_CMD(aclnnLightningIndexerBfOrderedS2, query, key, weights, starts, empty, empty, lengths, empty,
                 pages, empty, metadata, topk, width, q_layout, k_layout, mask, ratio, return_values, indices, values);
    return indices;
}
}  // namespace vllm_ascend::hisparse
