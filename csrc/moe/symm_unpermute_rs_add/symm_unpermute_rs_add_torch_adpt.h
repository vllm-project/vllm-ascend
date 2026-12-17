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

#ifndef SYMM_UNPERMUTE_RS_ADD_TORCH_ADPT_H
#define SYMM_UNPERMUTE_RS_ADD_TORCH_ADPT_H

namespace vllm_ascend {

void npu_sdma_signal_flag(at::Tensor& flag, const at::Tensor& src)
{
    TORCH_CHECK(flag.is_contiguous() && src.is_contiguous() &&
                flag.scalar_type() == at::kLong && src.scalar_type() == at::kLong &&
                flag.numel() >= 1 && src.numel() >= 1,
                "npu_sdma_signal_flag: flag and src must be contiguous int64 tensors with >= 1 element");
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    aclError err = aclrtMemcpyAsync(
        flag.data_ptr(), sizeof(int64_t),
        src.data_ptr(), sizeof(int64_t),
        ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
    TORCH_CHECK(err == ACL_ERROR_NONE,
                "npu_sdma_signal_flag: aclrtMemcpyAsync failed with error ", err);
}

at::Tensor npu_symm_unpermute_rs_add(
    const at::Tensor& permuted_tokens,
    const at::Tensor& sorted_indices,
    const at::Tensor& probs,
    const c10::optional<at::Tensor>& shared_out_opt,
    at::IntArrayRef peer_ptrs,
    int64_t rank_idx,
    int64_t num_ranks,
    int64_t m_pad,
    int64_t m_loc,
    int64_t max_m_pad,
    int64_t num_blocks = 64,
    const c10::optional<at::Tensor>& shared_ready_flag_opt = c10::nullopt)
{
    TORCH_CHECK(permuted_tokens.dim() == 2 && permuted_tokens.scalar_type() == at::kBFloat16,
                "npu_symm_unpermute_rs_add: permuted_tokens must be 2D bfloat16");
    TORCH_CHECK(sorted_indices.dim() == 1 && sorted_indices.scalar_type() == at::kInt,
                "npu_symm_unpermute_rs_add: sorted_indices must be 1D int32");
    TORCH_CHECK(probs.dim() == 2 && probs.scalar_type() == at::kBFloat16,
                "npu_symm_unpermute_rs_add: probs must be 2D bfloat16");
    TORCH_CHECK(num_ranks > 0 && num_ranks <= 8,
                "npu_symm_unpermute_rs_add: num_ranks must be in [1, 8]");
    TORCH_CHECK(static_cast<int64_t>(peer_ptrs.size()) == num_ranks,
                "npu_symm_unpermute_rs_add: peer_ptrs size must match num_ranks");
    TORCH_CHECK(m_loc >= 0 && m_loc <= m_pad && m_pad > 0 && m_pad <= max_m_pad,
                "npu_symm_unpermute_rs_add: invalid m_loc/m_pad/max_m_pad");

    const int64_t hidden = permuted_tokens.size(1);
    at::Tensor perm_c = permuted_tokens.contiguous();
    at::Tensor idx_c = sorted_indices.contiguous();
    at::Tensor probs_c = probs.contiguous();

    c10::optional<at::Tensor> shared_c = c10::nullopt;
    if (shared_out_opt.has_value() && shared_out_opt->defined() && m_loc > 0) {
        TORCH_CHECK(shared_out_opt->dim() == 2 && shared_out_opt->scalar_type() == at::kBFloat16 &&
                    shared_out_opt->size(0) == m_loc && shared_out_opt->size(1) == hidden,
                    "npu_symm_unpermute_rs_add: shared_out shape/dtype mismatch");
        shared_c = shared_out_opt->contiguous();
    }

    c10::optional<at::Tensor> flag_c = c10::nullopt;
    if (shared_c.has_value() && shared_ready_flag_opt.has_value() && shared_ready_flag_opt->defined()) {
        TORCH_CHECK(shared_ready_flag_opt->is_contiguous() &&
                    shared_ready_flag_opt->scalar_type() == at::kLong &&
                    shared_ready_flag_opt->numel() >= 1,
                    "npu_symm_unpermute_rs_add: shared_ready_flag must be contiguous int64 with >= 1 element");
        flag_c = *shared_ready_flag_opt;
    }

    // Allocate at least 1 row so ACLNN never short-circuits empty output tensors
    // on m_loc == 0 ranks (all ranks must enter the cross-rank SHMEM barrier).
    at::Tensor output_buf = at::empty({m_loc > 0 ? m_loc : 1, hidden}, perm_c.options());
    EXEC_NPU_CMD(aclnnSymmUnpermuteRsAdd,
                 perm_c,
                 idx_c,
                 probs_c,
                 shared_c,
                 flag_c,
                 peer_ptrs,
                 rank_idx,
                 num_ranks,
                 m_pad,
                 m_loc,
                 max_m_pad,
                 num_blocks,
                 output_buf);
    return m_loc > 0 ? output_buf : output_buf.slice(0, 0, 0);
}

}  // namespace vllm_ascend

#endif  // SYMM_UNPERMUTE_RS_ADD_TORCH_ADPT_H
