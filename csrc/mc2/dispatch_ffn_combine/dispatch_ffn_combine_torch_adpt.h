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
 * WITHOUT WARRANTIES OF CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef DISPATCH_FFN_COMBINE_TORCH_ADPT_H
#define DISPATCH_FFN_COMBINE_TORCH_ADPT_H

namespace vllm_ascend {
// The NPU view is INT32, but conversion to NZ must happen on bytes. Casting
// INT32 directly uses a different innermost block and silently permutes B.
inline bool IsW4A8ByteNz(const at::Tensor& weight)
{
    const auto& desc = NPUBridge::GetNpuStorageImplDesc(weight);
    return desc.npu_format_ == ACL_FORMAT_FRACTAL_NZ && !desc.storage_sizes_.empty() &&
           desc.storage_sizes_.back() == 32 && desc.data_type_.itemsize() == 1;
}

inline void CheckW4A8Weights(const at::Tensor& x, const at::TensorList& weight1, const at::TensorList& weight2)
{
    TORCH_CHECK(weight1.size() == weight2.size() && weight1[0].dim() == weight2[0].dim(),
                "Expected matching W4A8 weight lists and ranks");
    // A list of individual experts may keep a leading singleton. Gate/up panels always come in pairs.
    const auto& gateUp = weight1[0];
    const bool panels = weight1.size() == 1 ? gateUp.dim() == 4 : gateUp.dim() == 3 && gateUp.size(0) != 1;
    for (size_t i = 0; i < weight1.size(); ++i) {
        const auto& w1 = weight1[i];
        const auto& w2 = weight2[i];
        TORCH_CHECK(w1.scalar_type() == at::kInt && w2.scalar_type() == at::kInt &&
                    w1.device() == x.device() && w2.device() == x.device() &&
                    w1.sizes() == gateUp.sizes() && w2.sizes() == weight2[0].sizes(),
                    "Expected matching W4A8 weight lists and ranks");
        TORCH_CHECK(!panels || (w1.is_privateuseone() && w2.is_privateuseone() &&
                    IsW4A8ByteNz(w1) && IsW4A8ByteNz(w2)),
                    "W4A8 panels require INT8 NZ storage");
    }
}

void dispatch_ffn_combine(
    const at::Tensor& x,
    const at::TensorList& weight1,
    const at::TensorList& weight2,
    const at::Tensor& expert_idx,
    const at::TensorList& scale1,
    const at::TensorList& scale2,
    const at::TensorList& bias1,
    const at::TensorList& bias2,
    const at::Tensor& probs,
    c10::string_view group,
    int64_t max_output_size,
    at::Tensor& out,
    at::Tensor& expert_token_nums,
    const c10::optional<at::Tensor>& x_active_mask,
    double swiglu_limit,
    int64_t world_size
) {
    char *group_ep_ptr = const_cast<char *>(group.data());
    TORCH_CHECK(!weight1.empty() && !weight2.empty(), "Both weight lists are required");
    bool is_int8 = weight1[0].dtype() == at::kChar;
    bool is_int4 = weight1[0].dtype() == at::kInt;
    if (is_int8) {
        EXEC_NPU_CMD(aclnnDispatchFFNCombine,
                 x,
                 weight1,
                 weight2,
                 expert_idx,
                 scale1,
                 scale2,
                 probs,
                 x_active_mask.has_value() ? x_active_mask.value() : at::Tensor(),
                 group_ep_ptr,
                 max_output_size,
                 swiglu_limit,
                 world_size,
                 out,
                 expert_token_nums);
    } else if (is_int4){
        CheckW4A8Weights(x, weight1, weight2);
        EXEC_NPU_CMD(aclnnDispatchFFNCombineW4A8,
                 x,
                 weight1,
                 weight2,
                 expert_idx,
                 scale1,
                 scale2,
                 bias1,
                 bias2,
                 probs,
                 x_active_mask.has_value() ? x_active_mask.value() : at::Tensor(),
                 group_ep_ptr,
                 max_output_size,
                 swiglu_limit,
                 world_size,
                 out,
                 expert_token_nums);
    } else {
        EXEC_NPU_CMD(aclnnDispatchFFNCombineBF16,
                 x,
                 weight1,
                 weight2,
                 expert_idx,
                 scale1,
                 scale2,
                 probs,
                 group_ep_ptr,
                 max_output_size,
                 world_size,
                 out,
                 expert_token_nums);
    }
}
}
#endif
