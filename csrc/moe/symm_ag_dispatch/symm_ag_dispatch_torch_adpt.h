/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef SYMM_AG_DISPATCH_TORCH_ADPT_H
#define SYMM_AG_DISPATCH_TORCH_ADPT_H

namespace vllm_ascend {

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_symm_ag_dispatch(
    const at::Tensor& x_fp8,
    const at::Tensor& x_sf,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    at::IntArrayRef peer_ptrs,
    int64_t rank_idx,
    int64_t num_ranks,
    int64_t m_pad,
    int64_t num_experts,
    int64_t max_m_pad,
    int64_t num_blocks = 64)
{
    TORCH_CHECK(x_fp8.dim() == 2 && x_fp8.scalar_type() == at::kFloat8_e4m3fn,
                "npu_symm_ag_dispatch: x_fp8 must be 2D float8_e4m3fn");
    TORCH_CHECK(x_sf.scalar_type() == at::kFloat8_e8m0fnu || x_sf.scalar_type() == at::kByte,
                "npu_symm_ag_dispatch: x_sf must be float8_e8m0fnu or uint8");
    TORCH_CHECK(topk_ids.dim() == 2 &&
                (topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong),
                "npu_symm_ag_dispatch: topk_ids must be 2D int32 or int64");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.scalar_type() == at::kFloat,
                "npu_symm_ag_dispatch: topk_weights must be 2D float32");
    TORCH_CHECK(num_ranks > 0 && num_ranks <= 8,
                "npu_symm_ag_dispatch: num_ranks must be in [1, 8]");
    TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == num_ranks,
                "npu_symm_ag_dispatch: peer_ptrs size must match num_ranks");

    const int64_t m_loc = x_fp8.size(0);
    const int64_t hidden = x_fp8.size(1);
    const int64_t top_k = topk_ids.size(1);
    const int64_t sf_cols = hidden / 32;
    TORCH_CHECK(m_loc >= 0 && m_loc <= m_pad && m_pad > 0 && m_pad <= max_m_pad,
                "npu_symm_ag_dispatch: invalid m_loc/m_pad/max_m_pad");
    TORCH_CHECK(x_sf.numel() == m_loc * sf_cols,
                "npu_symm_ag_dispatch: x_sf numel mismatch");

    // Guarantee non-empty input tensors on m_loc == 0 ranks so ACLNN always launches
    // the kernel and participates in the cross-rank SHMEM epoch barrier.
    at::Tensor x_fp8_in = (m_loc > 0)
        ? x_fp8.contiguous()
        : at::empty({1, hidden}, x_fp8.options());
    const auto sf_e8m0_opts = x_fp8.options().dtype(at::kFloat8_e8m0fnu);
    at::Tensor x_sf_in = (m_loc > 0)
        ? x_sf.contiguous().reshape({m_loc, sf_cols}).view(at::kFloat8_e8m0fnu)
        : at::empty({1, sf_cols}, sf_e8m0_opts);
    at::Tensor ids_in = (m_loc > 0)
        ? topk_ids.contiguous()
        : at::empty({1, top_k}, topk_ids.options());
    at::Tensor wts_in = (m_loc > 0)
        ? topk_weights.contiguous()
        : at::empty({1, top_k}, topk_weights.options());

    const int64_t m_glob = num_ranks * m_pad;
    const int64_t total_pairs = m_glob * top_k;
    at::Tensor sorted_x = at::empty({total_pairs, hidden}, x_fp8.options());
    at::Tensor dyn_scale = at::empty({total_pairs, sf_cols}, sf_e8m0_opts);
    at::Tensor expanded_row_idx = at::empty({total_pairs}, x_fp8.options().dtype(at::kInt));
    at::Tensor expert_tokens = at::empty({num_experts}, x_fp8.options().dtype(at::kLong));
    at::Tensor topk_weights_bf16 = at::empty({m_glob, top_k}, x_fp8.options().dtype(at::kBFloat16));

    EXEC_NPU_CMD(aclnnSymmAgDispatch,
                 x_fp8_in,
                 x_sf_in,
                 ids_in,
                 wts_in,
                 peer_ptrs,
                 rank_idx,
                 num_ranks,
                 m_pad,
                 m_loc,
                 num_experts,
                 max_m_pad,
                 num_blocks,
                 sorted_x,
                 dyn_scale,
                 expanded_row_idx,
                 expert_tokens,
                 topk_weights_bf16);

    return std::make_tuple(sorted_x, dyn_scale, expanded_row_idx, expert_tokens, topk_weights_bf16);
}

}  // namespace vllm_ascend

#endif  // SYMM_AG_DISPATCH_TORCH_ADPT_H
