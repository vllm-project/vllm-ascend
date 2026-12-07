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

    extern void dcp_pack_output_lse_bf16_impl(
        void *stream,
        void *partial_output,
        void *lse,
        void *sum,
        void *mask,
        void *send,
        uint32_t num_tokens,
        uint32_t num_heads,
        uint32_t head_dim,
        uint64_t out_st,
        uint64_t out_sh,
        uint64_t lse_st,
        uint64_t lse_sh,
        uint64_t sum_st,
        uint64_t sum_sh,
        uint32_t from_stats,
        uint32_t has_mask,
        uint32_t aiv_num);

    extern void dcp_lse_combine_bf16_impl(
        void *stream,
        void *recv,
        void *local_out,
        void *local_lse,
        void *local_mask,
        void *out,
        uint32_t dcp_size,
        uint32_t num_tokens,
        uint32_t num_heads,
        uint32_t head_dim,
        uint64_t recv_sr,
        uint64_t recv_sh,
        uint64_t recv_st,
        uint64_t loc_st,
        uint64_t loc_sh,
        uint64_t loc_lse_st,
        uint64_t loc_lse_sh,
        uint32_t has_local,
        uint32_t has_local_mask,
        uint32_t aiv_num);

    extern void sharded_indexer_merge_owner_impl(
        void *stream,
        void *packed,
        void *output,
        uint32_t rows,
        uint32_t world,
        uint32_t owner,
        uint32_t interleave,
        uint32_t k,
        uint32_t aiv_num);

    extern void tiny_m_bf16_gemv_impl(
        void *stream,
        void *x,
        void *w,
        void *y,
        uint32_t M,
        uint32_t K,
        uint32_t N,
        uint32_t aic_num,
        bool out_fp32);

}
