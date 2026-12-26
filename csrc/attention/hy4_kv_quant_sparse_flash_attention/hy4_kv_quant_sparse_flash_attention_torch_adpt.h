// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace vllm_ascend {
inline at::Tensor npu_hy4_kv_quant_sparse_flash_attention(
    const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
    const at::Tensor& sinks, double scale, const c10::optional<at::Tensor>& actual_seq_lengths_kv,
    const c10::optional<at::Tensor>& dfly_kv, const c10::optional<at::Tensor>& block_table) {
    TORCH_CHECK(query.dim() == 4, "HY4 sparse attention expects a BSND query");
    TORCH_CHECK(!(dfly_kv.has_value() && block_table.has_value()), "HY4 DFly KV and block table are mutually exclusive");
    if (dfly_kv.has_value()) {
        TORCH_CHECK(kv.is_contiguous(), "HY4 DFly QSFA requires contiguous target KV storage");
    }
    auto output = at::empty({query.size(0), query.size(1), query.size(2), 512}, query.options());
    EXEC_NPU_CMD(aclnnHy4KvQuantSparseFlashAttention, query, kv, indices, sinks, actual_seq_lengths_kv,
                 dfly_kv, block_table, scale, output);
    return output;
}
}  // namespace vllm_ascend
