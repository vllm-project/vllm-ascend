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

    extern void gdn_recoverssm_compact_impl(
        void *stream, void *base_addr, void *block_strides, void *token_strides, void *source,
        void *counts, void *finals, void *boundaries, void *lengths, int32_t rows, int32_t layers,
        int32_t src_stride, int32_t null_page, int32_t channels, int32_t history, int32_t tile,
        bool align, bool index_is_int64, uint32_t block_dim);

    extern void gdn_recoverssm_verify_fp32_impl(
        void *stream, void *log_a, void *a, void *b, void *bias, void *q, void *k, void *v,
        void *state, void *replay, void *starts, void *slots, void *out, int32_t rows, int32_t hk,
        int32_t hv, int64_t state_stride, int64_t replay_stride, int32_t index_stride,
        int32_t a_stride, int32_t b_stride, int32_t v_stride, uint32_t block_dim);

    extern void gdn_recoverssm_commit_fp32_impl(
        void *stream, void *table, void *source, void *counts, void *final_idx, void *boundary,
        void *prefix, int32_t layers, int32_t batch, int32_t heads, int32_t index_stride,
        bool align, uint32_t block_dim);

    extern void gdn_recoverssm_step_meta_impl(
        void *stream, void *starts, void *slots, void *meta, int32_t tokens, int32_t rows,
        int32_t index_stride, int32_t pages, int32_t page_rows, int32_t write_row_map);

    extern void gdn_recoverssm_pack_verify_impl(
        void *stream, void *q, void *k, void *a, void *b, void *alog, void *bias, void *meta,
        void *packed, void *gates, int32_t q_stride, int32_t k_stride, int32_t a_stride,
        int32_t b_stride, bool precomputed_exp, bool alog_bf16, bool bias_bf16, uint32_t block_dim);

    extern void gdn_recoverssm_verify_bf16_cube_impl(
        void *stream, void *state, void *slots, void *packed, void *gate, void *yws, void *gws,
        void *v, void *replay, void *output, void *norm_z, void *norm_w, int32_t pages,
        int64_t replay_stride, int32_t value_stride, float norm_eps, bool prefetch_state,
        int32_t norm_mode, bool norm_weight_fp32);

    extern void gdn_recoverssm_commit_bf16_impl(
        void *stream, void *table, void *src, void *counts, void *finals, void *bounds,
        void *prefixes, int32_t rows, int32_t layers, int32_t src_stride, bool align);

}
