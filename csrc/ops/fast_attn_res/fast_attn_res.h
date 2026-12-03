// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int launch_fast_attn_res_fwd(
    void* stream,
    uint32_t block_dim,
    void* prefix,
    void* addend1,
    void* addend2,
    void* bank,
    void* proj,
    void* gamma,
    void* out_gamma,
    void* output,
    void* prefix_out,
    void* materialized,
    int64_t num_tokens,
    int64_t H,
    int64_t num_slots,
    int32_t valid,
    int32_t write_idx,
    int32_t save_mat,
    int32_t mix,
    int32_t concat_addends,
    float norm_eps,
    float out_eps);
