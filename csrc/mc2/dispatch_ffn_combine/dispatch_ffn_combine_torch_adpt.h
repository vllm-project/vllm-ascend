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

inline void CheckPrepackedW4A8(const at::Tensor& x, const at::TensorList& weight1,
                              const at::TensorList& weight2)
{
    TORCH_CHECK(x.dim() == 2 && weight1.size() == weight2.size(),
                "Prepacked W4A8 requires paired INT32 weights and a two-dimensional input");
    const auto hidden = x.size(1);
    constexpr int64_t panel = 256;
    // W13 [E, 2I/256, 256, H/8] and W2 [E, H/256, 256, I/8].
    // A list of individual experts omits the E dimension.
    const auto dims = weight1.size() == 1 ? 4 : 3;
    TORCH_CHECK(weight1[0].dim() == dims, "Expected stacked or per-expert W4A8 panels");
    const auto panels = weight1[0].size(-3);
    TORCH_CHECK(hidden > 0 && hidden % panel == 0 && panels > 0 && panels % 2 == 0,
                "W4A8 hidden and intermediate dimensions must be multiples of 256");
    for (size_t i = 0; i < weight1.size(); ++i) {
        const auto& w1 = weight1[i];
        const auto& w2 = weight2[i];
        TORCH_CHECK(w1.scalar_type() == at::kInt && w2.scalar_type() == at::kInt &&
                    w1.device() == x.device() && w2.device() == x.device() &&
                    w1.is_privateuseone() && w2.is_privateuseone() &&
                    IsW4A8ByteNz(w1) && IsW4A8ByteNz(w2) &&
                    w1.dim() == dims && w2.dim() == dims &&
                    (weight1.size() > 1 || (w1.size(0) > 0 && w1.size(0) == w2.size(0))) &&
                    w1.size(-3) == panels && w2.size(-3) == hidden / panel &&
                    w1.size(-2) == panel && w2.size(-2) == panel &&
                    w1.size(-1) == hidden / 8 && w2.size(-1) == (panels / 2) * (panel / 8),
                    "Expected paired prepacked W4A8 weights in INT8 NZ storage with matching panel layout");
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
    int64_t world_size,
    bool prepacked_w4a8
) {
    char *group_ep_ptr = const_cast<char *>(group.data());
    TORCH_CHECK(!weight1.empty() && !weight2.empty(), "Both weight lists are required");
    bool is_int8 = weight1[0].dtype() == at::kChar;
    bool is_int4 = weight1[0].dtype() == at::kInt;
    if (prepacked_w4a8) {
        CheckPrepackedW4A8(x, weight1, weight2);
        EXEC_NPU_CMD(aclnnDispatchFFNCombineW4A8V2,
                     x, weight1, weight2, expert_idx, scale1, scale2, bias1, bias2, probs,
                     x_active_mask.has_value() ? x_active_mask.value() : at::Tensor(),
                     group_ep_ptr, max_output_size, swiglu_limit, world_size, prepacked_w4a8,
                     out, expert_token_nums);
    } else if (is_int8) {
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
        // A gate/up pair has at least two panels. Preserve legacy per-expert
        // tensors that keep a leading singleton dimension.
        const auto& gateUp = weight1[0];
        const bool hasPanels = gateUp.dim() == (weight1.size() == 1 ? 4 : 3) &&
                               gateUp.size(-3) >= 2 && gateUp.size(-2) == 256;
        TORCH_CHECK(!hasPanels, "W4A8 panels require prepacked_w4a8=True");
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
