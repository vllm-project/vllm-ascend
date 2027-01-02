/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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

#pragma once

#include <optional>
#include <torch/library.h>

#include <vector>
#include "kernels/types.h"
#include "torch_npu/csrc/aten/common/from_blob.h"

namespace vllm_ascend {
  extern void bgmv_shrink_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *indices,
        uint32_t indicesSize,
        void *y, 
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        float scale);

    extern void bgmv_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *indices,
        uint32_t indicesSize,
        void *y,
        void *y_out,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t slice_offset,
        uint32_t output_full_dim);

    extern void sgmv_shrink_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *loraIndices,
        uint32_t loraIndicesSize,
        void *seqLen,
        uint32_t seqLenSize,
        void *y,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t input_hidden_dim,
        uint32_t lora_rank,
        float scale);

    extern void sgmv_expand_impl(
        AscendType type,
        void *stream,
        void *x,
        void *weight,
        void *loraIndices,
        uint32_t loraIndicesSize,
        void *seqLen,
        uint32_t seqLenSize,
        void *y,
        void *y_out,
        uint32_t batch_size,
        uint32_t num_tokens_per_core,
        uint32_t lora_rank,
        uint32_t output_hidden_dim,
        uint32_t slice_offset,
        uint32_t output_full_dim);

    extern void w4a8_small_m_gmm1_swiglu_impl(
        void *stream,
        uint32_t block_dim,
        void *x_bf16,
        void *w13_nz,
        void *w13_scale_i64,
        void *topk_ids,
        void *out_f32,
        uint32_t T,
        uint32_t top_k,
        uint32_t K,
        uint32_t N_half,
        uint32_t num_experts);

    extern void w4a8_small_m_gmm2_unpermute_f32_impl(
        void *stream,
        uint32_t block_dim,
        void *act_f32,
        void *w2_nz,
        void *w2_scale_i64,
        void *topk_ids,
        void *probs,
        void *out_bf16,
        uint32_t T,
        uint32_t top_k,
        uint32_t K,
        uint32_t N,
        uint32_t num_experts);

    extern void w4a8_small_m_gmm2_unpermute_impl(
        void *stream,
        uint32_t block_dim,
        void *x,
        void *x_scale,
        void *w2_nz,
        void *w2_scale_i64,
        void *topk_ids,
        void *expanded_row_idx,
        void *probs,
        void *out,
        uint32_t T,
        uint32_t top_k,
        uint32_t K,
        uint32_t N,
        uint32_t num_experts);

}
