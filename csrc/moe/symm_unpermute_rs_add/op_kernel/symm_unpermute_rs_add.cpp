/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "kernel_operator.h"
#include "symm_unpermute_rs_add_tiling.h"

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>

namespace p3_symm_aclnn {

static constexpr uint32_t kNumMaxRanks = 8;
static constexpr uint32_t kMaxTopK = 16;
static constexpr uint32_t kMaxTileH = 5120;
static constexpr uint32_t kVecBF16 = 128;
static constexpr uint32_t kL2SectorBytes = 128;
static constexpr uint64_t kEpochOffset = 0;
static constexpr uint64_t kFlagsOffset = 128;
static constexpr uint64_t kDataOffset = 2048;

static constexpr uint32_t kUbInOffset = 0;
static constexpr uint32_t kUbOutOffset = 163840;
static constexpr uint32_t kUbWeightsOffset = 174080;

static constexpr uint64_t kTimeoutCycles = 60ull * 1000000000ull;

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64ull) {
    const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

__simd_vf__ inline void vf_weighted_unpermute(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ float* weights,
    __ubuf__ bfloat16_t* output,
    uint32_t top_k,
    uint32_t tile_h
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, static_cast<int16_t>(0));

    __ubuf__ bfloat16_t* out_ptr = output;
    for (uint32_t ch = 0; ch < tile_h; ch += kVecBF16) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);

        __ubuf__ bfloat16_t* in_ptr = inputs + ch;
        for (uint32_t k = 0; k < top_k; ++k) {
            vector_bfloat16_t val_bf16;
            vector_float val0, val1;
            asc_loadalign_postupdate(val_bf16, in_ptr, tile_h);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(val0),
                      reinterpret_cast<vector_bfloat16_t&>(val1),
                      zero_bf16, val_bf16);
            const float w = weights[k];
            asc_mul_scalar(val0, val0, w, mask_b32);
            asc_mul_scalar(val1, val1, w, mask_b32);
            asc_add(sum0, sum0, val0, mask_b32);
            asc_add(sum1, sum1, val1, mask_b32);
        }

        vector_bfloat16_t out0, out1;
        asc_float2bfloat16_rn(out0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_ptr),
                            reinterpret_cast<vector_float&>(out0), mask_b32);
        out_ptr += kVecBF16 / 2;
        asc_float2bfloat16_rn(out1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_ptr),
                            reinterpret_cast<vector_float&>(out1), mask_b32);
        out_ptr += kVecBF16 / 2;
    }
}

__simd_vf__ inline void vf_reduce_sum(
    __ubuf__ bfloat16_t* inputs,
    __ubuf__ bfloat16_t* output,
    uint32_t num_inputs,
    uint32_t tile_h
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, static_cast<int16_t>(0));

    __ubuf__ bfloat16_t* out_ptr = output;
    for (uint32_t ch = 0; ch < tile_h; ch += kVecBF16) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);

        __ubuf__ bfloat16_t* in_ptr = inputs + ch;
        for (uint32_t i = 0; i < num_inputs; ++i) {
            vector_bfloat16_t val_bf16;
            vector_float val0, val1;
            asc_loadalign_postupdate(val_bf16, in_ptr, tile_h);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(val0),
                      reinterpret_cast<vector_bfloat16_t&>(val1),
                      zero_bf16, val_bf16);
            asc_add(sum0, sum0, val0, mask_b32);
            asc_add(sum1, sum1, val1, mask_b32);
        }

        vector_bfloat16_t out0, out1;
        asc_float2bfloat16_rn(out0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_ptr),
                            reinterpret_cast<vector_float&>(out0), mask_b32);
        out_ptr += kVecBF16 / 2;
        asc_float2bfloat16_rn(out1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(reinterpret_cast<__ubuf__ float*>(out_ptr),
                            reinterpret_cast<vector_float&>(out1), mask_b32);
        out_ptr += kVecBF16 / 2;
    }
}

__aicore__ __forceinline__ uint32_t choose_h_tiles(uint32_t num_rows, uint32_t hidden, uint32_t num_cores) {
    const uint32_t vec_blocks = hidden / kVecBF16;
    if (num_rows == 0 || vec_blocks == 0) {
        return 1;
    }
    uint32_t best = 1;
    for (uint32_t d = 1; d <= vec_blocks; ++d) {
        if (vec_blocks % d == 0) {
            if (num_rows * d <= num_cores) {
                best = d;
            }
        }
    }
    return best;
}

} // namespace p3_symm_aclnn
#endif

extern "C" __global__ __aicore__ void symm_unpermute_rs_add(
    GM_ADDR permuted_tokens,
    GM_ADDR sorted_indices,
    GM_ADDR probs,
    GM_ADDR shared_out,
    GM_ADDR shared_ready_flag,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SymmUnpermuteRsAddTilingData);
    (void)workspace;
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
    using namespace p3_symm_aclnn;

    auto* td = reinterpret_cast<__gm__ const SymmUnpermuteRsAddTilingData*>(tiling);
    const uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t nblocks = static_cast<uint32_t>(AscendC::GetBlockNum());
    const uint32_t rank_idx = td->rank_idx;
    const uint32_t num_ranks = td->num_ranks;
    const uint32_t m_pad = td->m_pad;
    const uint32_t m_loc = td->m_loc;
    const uint32_t hidden = td->hidden;
    const uint32_t top_k = td->top_k;
    const uint32_t max_m_pad = td->max_m_pad;
    const uint32_t has_shared_flag = td->has_shared_out;
    uint64_t peer_ptrs[kNumMaxRanks];
    for (uint32_t r = 0; r < num_ranks; ++r) {
        peer_ptrs[r] = td->peer_ptrs[r];
    }

    const uint32_t m_global = num_ranks * m_pad;
    const uint64_t local_base = peer_ptrs[rank_idx];
    const uint64_t slot_elems = static_cast<uint64_t>(max_m_pad) * num_ranks * hidden;
    const uint64_t slot_bytes = ((slot_elems * sizeof(bfloat16_t) + kL2SectorBytes - 1) / kL2SectorBytes) * kL2SectorBytes;

    auto* local_epoch_ptr = reinterpret_cast<__gm__ uint64_t*>(local_base + kEpochOffset);
    const uint64_t epoch = asc_load_dev(local_epoch_ptr) + 1ull;
    const uint32_t slot = static_cast<uint32_t>(epoch & 1ull);
    const uint64_t slot_data_offset = kDataOffset + static_cast<uint64_t>(slot) * slot_bytes;

    auto* ub_in = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbInOffset);
    auto* ub_out = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbOutOffset);
    auto* ub_weights = reinterpret_cast<__ubuf__ float*>(kUbWeightsOffset);

    auto* permuted_gm = reinterpret_cast<__gm__ bfloat16_t*>(permuted_tokens);
    auto* indices_gm = reinterpret_cast<__gm__ int32_t*>(sorted_indices);
    auto* probs_u16_gm = reinterpret_cast<__gm__ uint16_t*>(probs);

    const uint32_t p1_h_tiles = choose_h_tiles(m_global, hidden, nblocks);
    const uint32_t p1_tile_h = hidden / p1_h_tiles;
    const uint32_t p1_total_tasks = m_global * p1_h_tiles;

    bool p1_ran = false;
    for (uint32_t task = bid; task < p1_total_tasks; task += nblocks) {
        if (p1_ran) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        }

        const uint32_t m = task / p1_h_tiles;
        const uint32_t h_idx = task % p1_h_tiles;
        const uint32_t col_base = h_idx * p1_tile_h;
        const uint32_t base_k = m * top_k;

        for (uint32_t k = 0; k < top_k; ++k) {
            const int32_t src_row = asc_load_dev(indices_gm + base_k + k);
            const uint16_t w_bf16 = asc_load_dev(probs_u16_gm + base_k + k);
            const uint32_t w_f32_bits = static_cast<uint32_t>(w_bf16) << 16;
            ub_weights[k] = __builtin_bit_cast(float, w_f32_bits);

            asc_copy_gm2ub_align(
                ub_in + static_cast<uint64_t>(k) * p1_tile_h,
                permuted_gm + static_cast<uint64_t>(src_row) * hidden + col_base,
                1,
                p1_tile_h * sizeof(bfloat16_t),
                0, 0, false,
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                p1_tile_h * sizeof(bfloat16_t),
                p1_tile_h * sizeof(bfloat16_t));
        }

        asc_sync_data_barrier(DSB_UB);
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

        vf_weighted_unpermute(ub_in, ub_weights, ub_out, top_k, p1_tile_h);

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

        const uint32_t dst_rank = m / m_pad;
        const uint32_t local_m = m % m_pad;
        const uint64_t dst_addr = peer_ptrs[dst_rank] + slot_data_offset +
            (static_cast<uint64_t>(local_m * num_ranks + rank_idx) * hidden + col_base) * sizeof(bfloat16_t);
        auto* dst_gm = reinterpret_cast<__gm__ bfloat16_t*>(dst_addr);

        asc_copy_ub2gm_align(
            dst_gm,
            ub_out,
            1,
            p1_tile_h * sizeof(bfloat16_t),
            asc_store_l2_cache_mode::NOTALLOC_CLEAN,
            p1_tile_h * sizeof(bfloat16_t),
            p1_tile_h * sizeof(bfloat16_t));

        p1_ran = true;
    }

    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);

    asc_sync_inter_arrive(PIPE_MTE3, 0);
    asc_sync_inter_wait(PIPE_S, 0);

    if (bid < num_ranks) {
        const uint32_t peer = (rank_idx + bid) % num_ranks;
        auto* remote_flag_ptr = reinterpret_cast<__gm__ uint64_t*>(
            peer_ptrs[peer] + kFlagsOffset + static_cast<uint64_t>(rank_idx) * kL2SectorBytes);
        asc_store_dev(remote_flag_ptr, epoch);
        asc_sync_data_barrier(DSB_DDR);

        auto* local_flag_ptr = reinterpret_cast<__gm__ uint64_t*>(
            local_base + kFlagsOffset + static_cast<uint64_t>(peer) * kL2SectorBytes);
        const uint64_t start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
        while (asc_load_dev(local_flag_ptr) < epoch) {
            if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kTimeoutCycles) {
                trap();
            }
            backoff();
        }
    }

    if (bid == 0) {
        asc_store_dev(local_epoch_ptr, epoch);
        asc_sync_data_barrier(DSB_DDR);
    }

    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_inter_arrive(PIPE_MTE2, 1);
    asc_sync_inter_wait(PIPE_MTE2, 1);

    if (m_loc == 0) {
        return;
    }

    const uint32_t p3_h_tiles = choose_h_tiles(m_loc, hidden, nblocks);
    const uint32_t p3_tile_h = hidden / p3_h_tiles;
    const uint32_t p3_total_tasks = m_loc * p3_h_tiles;
    const bool has_shared = ((has_shared_flag & 1u) != 0u) && (shared_out != nullptr);
    const bool wait_shared_flag =
        ((has_shared_flag & 2u) != 0u) && has_shared && (shared_ready_flag != nullptr);
    const uint32_t num_inputs = num_ranks + (has_shared ? 1u : 0u);

    auto* local_slot_gm = reinterpret_cast<__gm__ bfloat16_t*>(local_base + slot_data_offset);
    auto* shared_gm = reinterpret_cast<__gm__ bfloat16_t*>(shared_out);
    auto* output_gm = reinterpret_cast<__gm__ bfloat16_t*>(output);

    if (wait_shared_flag) {
        // Overlap task 0's 8-peer UBMEM load with polling the 0-AIV SDMA shared-ready flag.
        if (bid < p3_total_tasks) {
            const uint32_t local_m0 = bid / p3_h_tiles;
            const uint32_t h_idx0 = bid % p3_h_tiles;
            const uint32_t col_base0 = h_idx0 * p3_tile_h;
            asc_copy_gm2ub_align(
                ub_in,
                local_slot_gm + static_cast<uint64_t>(local_m0 * num_ranks) * hidden + col_base0,
                num_ranks,
                p3_tile_h * sizeof(bfloat16_t),
                0, 0, false,
                asc_load_l2_cache_mode::NOTALLOC_DROP,
                static_cast<uint64_t>(hidden) * sizeof(bfloat16_t),
                static_cast<uint64_t>(p3_tile_h) * sizeof(bfloat16_t));
        }
        if (bid == 0) {
            auto* sr_ptr = reinterpret_cast<__gm__ uint64_t*>(shared_ready_flag);
            const uint64_t sr_start = static_cast<uint64_t>(asc_get_system_cycle());
            while (asc_load_dev(sr_ptr) == 0ull) {
                if (static_cast<uint64_t>(asc_get_system_cycle()) - sr_start >= kTimeoutCycles) {
                    trap();
                }
                backoff();
            }
            asc_store_dev(sr_ptr, 0ull);
            asc_sync_data_barrier(DSB_DDR);
        }
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_inter_arrive(PIPE_MTE2, 2);
        asc_sync_inter_wait(PIPE_MTE2, 2);
    }

    bool p3_ran = false;
    for (uint32_t task = bid; task < p3_total_tasks; task += nblocks) {
        if (p3_ran) {
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        const uint32_t local_m = task / p3_h_tiles;
        const uint32_t h_idx = task % p3_h_tiles;
        const uint32_t col_base = h_idx * p3_tile_h;

        if (!(wait_shared_flag && !p3_ran)) {
            asc_copy_gm2ub_align(
                ub_in,
                local_slot_gm + static_cast<uint64_t>(local_m * num_ranks) * hidden + col_base,
                num_ranks,
                p3_tile_h * sizeof(bfloat16_t),
                0, 0, false,
                asc_load_l2_cache_mode::NOTALLOC_DROP,
                static_cast<uint64_t>(hidden) * sizeof(bfloat16_t),
                static_cast<uint64_t>(p3_tile_h) * sizeof(bfloat16_t));
        }

        if (has_shared) {
            asc_copy_gm2ub_align(
                ub_in + static_cast<uint64_t>(num_ranks) * p3_tile_h,
                shared_gm + static_cast<uint64_t>(local_m) * hidden + col_base,
                1,
                p3_tile_h * sizeof(bfloat16_t),
                0, 0, false,
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                static_cast<uint64_t>(p3_tile_h) * sizeof(bfloat16_t),
                static_cast<uint64_t>(p3_tile_h) * sizeof(bfloat16_t));
        }

        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

        vf_reduce_sum(ub_in, ub_out, num_inputs, p3_tile_h);

        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

        asc_copy_ub2gm_align(
            output_gm + static_cast<uint64_t>(local_m) * hidden + col_base,
            ub_out,
            1,
            p3_tile_h * sizeof(bfloat16_t),
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            static_cast<uint64_t>(p3_tile_h) * sizeof(bfloat16_t),
            static_cast<uint64_t>(p3_tile_h) * sizeof(bfloat16_t));

        p3_ran = true;
    }
#endif
}
