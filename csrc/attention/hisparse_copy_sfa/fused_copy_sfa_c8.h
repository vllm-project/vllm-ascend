// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" void launch_ub_miss_gather_c8(
    uint32_t blockDim, void* stream,
    void* host_kv, void* hot_kv,
    void* miss_host_rows, void* miss_hot_slots, void* miss_cnt,
    uint32_t B, uint32_t U_miss_cap, uint32_t host_rows, uint32_t hot_rows);

extern "C" void launch_fused_copy_sfa_c8_sharedkv(
    uint32_t blockDim, void* stream,
    void* Q, void* host_kv, void* hot_kv,
    void* hit_hot_slots, void* hit_tok_mask, void* hit_cnt,
    void* miss_host_rows, void* miss_hot_slots, void* miss_tok_mask, void* miss_cnt,
    void* Out, void* ws_k_hit, void* ws_k_miss, void* ws_p,
    uint32_t B, uint32_t T, uint32_t U_hit_cap, uint32_t U_miss_cap,
    uint32_t host_rows, uint32_t hot_rows, float scale_value);
