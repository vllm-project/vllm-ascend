// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" int launch_fast_situ_mx_quant_v4(
    void* stream,
    uint32_t block_dim,
    void* x,
    void* y,
    void* mxscale,
    void* group_list,
    int64_t m_buf,
    int64_t n_dim,
    int64_t gl_len,
    int64_t gl_type,
    int32_t tile_rows_hint,
    float beta,
    float linear_beta,
    int32_t activate_left);
