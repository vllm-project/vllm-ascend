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

#ifndef TP_MOE_FUSED_MLP_TORCH_ADPT_H
#define TP_MOE_FUSED_MLP_TORCH_ADPT_H

namespace vllm_ascend {

at::Tensor npu_tp_moe_fused_mlp(
    const at::Tensor& x,
    const at::Tensor& x_sf,
    const at::Tensor& expert_tokens,
    const at::Tensor& w13,
    const at::Tensor& w13_sf,
    const at::Tensor& w2,
    const at::Tensor& w2_sf,
    at::Tensor& inter_fp8,
    at::Tensor& inter_sf,
    at::Tensor& meta_buf,
    double activation_clamp = 10.0,
    const c10::optional<at::Tensor>& out = c10::nullopt)
{
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kFloat8_e4m3fn,
                "npu_tp_moe_fused_mlp: x must be 2D float8_e4m3fn");
    TORCH_CHECK(x_sf.dim() == 2 && x_sf.scalar_type() == at::kShort,
                "npu_tp_moe_fused_mlp: x_sf must be 2D int16");
    TORCH_CHECK(expert_tokens.dim() == 1 && expert_tokens.scalar_type() == at::kLong,
                "npu_tp_moe_fused_mlp: expert_tokens must be 1D int64");
    TORCH_CHECK(w13.dim() == 3 && w13.scalar_type() == at::kByte,
                "npu_tp_moe_fused_mlp: w13 must be 3D uint8");
    TORCH_CHECK(w13_sf.dim() == 3 && w13_sf.scalar_type() == at::kShort,
                "npu_tp_moe_fused_mlp: w13_sf must be 3D int16");
    TORCH_CHECK(w2.dim() == 3 && w2.scalar_type() == at::kByte,
                "npu_tp_moe_fused_mlp: w2 must be 3D uint8");
    TORCH_CHECK(w2_sf.scalar_type() == at::kShort,
                "npu_tp_moe_fused_mlp: w2_sf must be int16");
    TORCH_CHECK(inter_fp8.is_contiguous() && inter_fp8.scalar_type() == at::kByte,
                "npu_tp_moe_fused_mlp: inter_fp8 must be contiguous uint8");
    TORCH_CHECK(inter_sf.is_contiguous() && inter_sf.scalar_type() == at::kShort,
                "npu_tp_moe_fused_mlp: inter_sf must be contiguous int16");
    TORCH_CHECK(meta_buf.is_contiguous() && meta_buf.scalar_type() == at::kLong,
                "npu_tp_moe_fused_mlp: meta_buf must be contiguous int64");

    const int64_t num_tokens = x.size(0);
    const int64_t hidden = x.size(1);
    at::Tensor output;
    if (out.has_value()) {
        output = out.value();
        TORCH_CHECK(output.dim() == 2 && output.size(0) == num_tokens && output.size(1) == hidden,
                    "npu_tp_moe_fused_mlp: out must have shape (num_tokens, hidden)");
        TORCH_CHECK(output.scalar_type() == at::kBFloat16 && output.is_contiguous() && output.device() == x.device(),
                    "npu_tp_moe_fused_mlp: out must be contiguous bfloat16 on same device as x");
    } else {
        output = at::empty({num_tokens, hidden}, x.options().dtype(at::kBFloat16));
    }
    if (num_tokens == 0) {
        return output;
    }

    at::Tensor x_c = x.contiguous();
    at::Tensor x_sf_c = x_sf.contiguous();
    at::Tensor exp_c = expert_tokens.contiguous();
    at::Tensor w13_c = w13.contiguous();
    at::Tensor w13_sf_c = w13_sf.contiguous();
    at::Tensor w2_c = w2.contiguous();
    at::Tensor w2_sf_c = w2_sf.contiguous();

    EXEC_NPU_CMD(aclnnTpMoeFusedMlp,
                 x_c,
                 x_sf_c,
                 exp_c,
                 w13_c,
                 w13_sf_c,
                 w2_c,
                 w2_sf_c,
                 inter_fp8,
                 inter_sf,
                 meta_buf,
                 activation_clamp,
                 output);
    return output;
}

}  // namespace vllm_ascend

#endif  // TP_MOE_FUSED_MLP_TORCH_ADPT_H
