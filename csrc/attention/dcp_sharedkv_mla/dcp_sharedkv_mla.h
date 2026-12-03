// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

extern "C" void launch_dcp_sharedkv_dgd(
    uint32_t blockDim,
    void* stream,
    void* kv_cache,
    void* block_table,
    void* sparse_indices,
    void* local_topk_len,
    void* k_out,
    void* tok_mask_out,
    void* unique_cnt_out,
    void* ws_cnt,
    uint32_t B_dp,
    uint32_t T,
    uint32_t topk_stride,
    uint32_t max_blocks,
    uint32_t U_cap,
    uint32_t max_kv_pos,
    uint32_t mode);

extern "C" void launch_dcp_sharedkv_masked_flash_mla_lse(
    uint32_t blockDim,
    void* stream,
    void* Q,
    void* K_compact,
    void* tok_mask,
    void* unique_cnt,
    void* Out,
    void* Lse,
    void* ws_p,
    uint32_t B_dp,
    uint32_t T,
    uint32_t U_cap,
    float scale_value);
