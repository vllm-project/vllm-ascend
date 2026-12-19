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
#ifndef QUANT_BATCH_MATMUL_V3_TORCH_ADPT_H
#define QUANT_BATCH_MATMUL_V3_TORCH_ADPT_H
#include <c10/util/accumulate.h>

namespace vllm_ascend {

at::Tensor quant_batch_matmul_v3(
    const at::Tensor &x1,
    const at::Tensor &x2,
    const at::Tensor &scale,
    const c10::optional<at::Tensor> &offset,
    const c10::optional<at::Tensor> &pertoken_scale,
    const c10::optional<at::Tensor> &bias,
    bool transpose_x1,
    bool transpose_x2,
    int64_t group_size)
{
    // The device kernel advances both operands for each batch. When all token rows
    // share one weight matrix, pass them to ACLNN as a single matrix instead.
    const bool shared_weight = x2.dim() == 2 && pertoken_scale.has_value() && !transpose_x1 && !transpose_x2;
    const bool shared_weight_rows = x1.dim() != 2 && shared_weight;
    TORCH_CHECK(x2.dim() >= 2 && (x1.dim() >= 2 || (x1.dim() == 1 && shared_weight_rows)),
                "quant_batch_matmul_v3: expected matrix operands, or a token vector with shared weight and pertoken_scale");
    const int64_t n = transpose_x2 ? x2.size(-2) : x2.size(-1);
    auto out_shape = x1.sizes().vec();
    if (transpose_x1) {
        out_shape[out_shape.size() - 2] = x1.size(-1);
    }
    out_shape.back() = n;
    // Kernel output is FP16 (op_def declares DT_FLOAT16 for all variants).
    at::Tensor out = at::empty(out_shape, x1.options().dtype(at::kHalf));

    // The device kernel indexes token scales densely by batch and row.
    auto token_scales = pertoken_scale;
    if (token_scales.has_value() && !token_scales->is_contiguous()) {
        token_scales = token_scales->contiguous();
    }
    at::Tensor x1_view, out_view;
    if (shared_weight_rows) {
        const int64_t rows = c10::multiply_integers(x1.sizes().slice(0, x1.dim() - 1));
        TORCH_CHECK(token_scales->numel() == rows, "quant_batch_matmul_v3: expected one pertoken_scale per row");
        x1_view = x1.contiguous().view({rows, x1.size(-1)});
        token_scales = token_scales->view({rows});
        out_view = out.view({rows, n});
    } else if (shared_weight && !x1.is_contiguous()) {
        // The kernel reads consecutive K elements even for a two-dimensional activation.
        x1_view = x1.contiguous();
    }
    const auto &activation = x1_view.defined() ? x1_view : x1;
    auto &output = shared_weight_rows ? out_view : out;

    // Per-channel scale DMA also expects adjacent values in the shared-weight path.
    at::Tensor dense_scale;
    if (shared_weight && scale.dim() == 1 && !scale.is_contiguous()) {
        dense_scale = scale.contiguous();
    }
    const auto &channel_scale = dense_scale.defined() ? dense_scale : scale;

    // The generated aclnn wrapper selects the FRACTAL_NZ / ND kernel variant
    // from x2's storage format, so no format dispatch is needed here.
    // dtype is the output dtype code: 1 = FP16. It must be an lvalue --
    // EXEC_NPU_CMD forwards arguments as non-const lvalue references.
    const int64_t dtype = 1;
    EXEC_NPU_CMD(aclnnQuantBatchMatmulV3,
                 activation,
                 x2,
                 channel_scale,
                 offset,
                 bias,
                 token_scales,
                 dtype,
                 transpose_x1,
                 transpose_x2,
                 group_size,
                 output);
    return out;
}

}
#endif
