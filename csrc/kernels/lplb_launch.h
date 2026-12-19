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

/*!
 * \file lplb_launch.h
 * \brief Compile-time constants and launch declarations shared by the bisheng
 *        kernel translation unit and the g++ plugin translation unit.
 *
 * The compile-time constants of the CUDA reference implementation
 * (``GROUP_SIZE``, ``DUP_PER_RANK``, ``BLOCK_DIM`` and the logical expert
 * count) are covered here by template instantiation and fixed constants
 * instead of NVRTC runtime compilation.
 */

#ifndef LPLB_LAUNCH_H
#define LPLB_LAUNCH_H

#include <cstdint>

#ifndef GM_ADDR
#define GM_ADDR void*
#endif

//: Number of logical routed experts of the accepted CUBE_8P2E topology.
constexpr int32_t LPLB_N_LOGICAL = 256;
//: Experts per routing group (CUDA ``GROUP_SIZE``), fixed by template instantiation.
constexpr int32_t LPLB_GROUP_SIZE = 8;
//: Duplicate experts per rank (CUDA ``DUP_PER_RANK``), fixed by template instantiation.
constexpr int32_t LPLB_DUP_PER_RANK = 2;
//: Default alignment granularity (CUDA ``blockDim.x`` default of the reference tests).
constexpr int32_t LPLB_BLOCK_DIM = 256;

extern "C" {

//! ``count_idx``: per-segment inclusive prefix histogram of logical experts.
void launch_lplb_count_idx(GM_ADDR idx, GM_ADDR matrix_out, GM_ADDR total_out,
                           int32_t n_elements, int32_t n_sms, int32_t align,
                           void* stream);

//! ``map_idx``: logical to physical expert mapping (499/41 distribution).
void launch_lplb_map_idx(GM_ADDR mapping_idx, GM_ADDR o_weight,
                         GM_ADDR workload_by_sm, GM_ADDR o2r, GM_ADDR phy2log,
                         GM_ADDR mapping_idx_out, int32_t n_elements,
                         int32_t n_sms, int32_t align, int32_t n_group,
                         int32_t n_local_experts, int32_t n_combined_experts,
                         void* stream);

void launch_lplb_map_translated(GM_ADDR mapping_idx, GM_ADDR o_weight,
                         GM_ADDR workload_by_sm, GM_ADDR o2r, GM_ADDR phy2log,
                         GM_ADDR mapping_idx_out, GM_ADDR translate, int32_t n_elements,
                         int32_t n_sms, int32_t align, int32_t n_group,
                         int32_t n_local_experts, int32_t n_combined_experts,
                         void* stream);

}  // extern "C"

#endif  // LPLB_LAUNCH_H
