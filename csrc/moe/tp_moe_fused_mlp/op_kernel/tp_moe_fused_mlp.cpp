/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "kernel_operator.h"
#include "tp_moe_fused_mlp_tiling.h"

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
#include <cstdint>
#include <c_api/asc_simd.h>
#include <c_api/cache_ctrl/cache_ctrl.h>
#include "vendor/deep_gemm/ascend.hpp"

namespace tp_megamoe {
using namespace deep_gemm;

constexpr uint32_t kMaxExperts = 512;
constexpr uint32_t kMaxActiveBlocks = 2048;
constexpr uint32_t kMetaStrideU64 = kMaxActiveBlocks + 16; // 2064 u64 = 16512 B (128B aligned)

// meta_buf layout (uint64_t indices, zero-initialized once on allocation):
//   [0, 512)                       : AIV0 per-core generation counter (128B sector / core)
//   [512, 1024)                    : AIV1 per-core generation counter (128B sector / core)
//   [1024, 1024 + 2048*5*16)       : ready_flags[(b_idx * 5 + n1_idx) * 16] (128B sector / (b,n1))
//   [164864, 164864 + 32*2064)     : per-core packed ActiveBlock metadata (total = 230912 u64 = 1.76 MiB)
constexpr uint32_t kGenAiv0Offset = 0;
constexpr uint32_t kGenAiv1Offset = kNumAICores * 16;                               // 512
constexpr uint32_t kReadyFlagsOffset = kGenAiv1Offset + kNumAICores * 16;           // 1024
constexpr uint32_t kMaxN1Blocks = 5;
constexpr uint32_t kPerCoreMetaOffset = kReadyFlagsOffset + kMaxActiveBlocks * kMaxN1Blocks * 16; // 41984

constexpr uint32_t BLOCK_M = 32;
constexpr uint32_t BLOCK_N1 = 128;      // 64 gate + 64 up -> 64 output cols (1 SF pair)
constexpr uint32_t BLOCK_N1_HALF = 64;  // 32 gate + 32 up -> 32 output cols (I=288 tail block)
constexpr uint32_t BLOCK_K1 = 512;      // 128 * 512 = 64 KiB FP8, 32 KiB packed FP4
constexpr uint32_t MAD_K1 = 256;
constexpr uint32_t BLOCK_N2 = 256;
constexpr uint32_t BLOCK_K2 = 256;
constexpr uint32_t MAD_N2 = 128;

constexpr uint32_t kNumL1AStages = 3;
constexpr uint32_t kNumL1BStages = 3;
constexpr uint32_t kNumSFStages = 4;
constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t kNumFP4StagesA = 4;
constexpr uint32_t kNumNZStagesA = 2;
constexpr uint32_t kNumEpiStages = 2;

// Pipe events (AIC): L1A uses 0..2, SF uses 3..6 (total 7 <= 8)
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kSFFull{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kSFEmpty{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

// Intra-block events
// Subblock 0 (AIV0 <-> AIC): L1B stages 0..2, metadata ready flag 5
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};
constexpr IntraBlockEvent<0> kMetaReady{5};
// Subblock 1 (AIV1 <-> AIC): Linear1 epilogue stages 0..1
constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};

// Pipe events (AIV0)
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMetaLoadDone{7};
constexpr PipeEvent<PIPE_S, PIPE_MTE3> kMetaPackDone{7};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kMetaStoreDone{6};

// Pipe events (AIV1)
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kInterStoreDone{6};

struct ActiveBlock {
    uint16_t expert_id;
    uint16_t row_start;
    uint16_t valid_m;
};

__aicore__ __forceinline__ uint64_t pack_block(uint16_t e, uint16_t row_start, uint16_t valid_m) {
    return static_cast<uint64_t>(e) |
           (static_cast<uint64_t>(row_start) << 16) |
           (static_cast<uint64_t>(valid_m) << 32);
}

__aicore__ __forceinline__ ActiveBlock unpack_block(uint64_t v) {
    ActiveBlock b;
    b.expert_id = static_cast<uint16_t>(v & 0xFFFFu);
    b.row_start = static_cast<uint16_t>((v >> 16) & 0xFFFFu);
    b.valid_m = static_cast<uint16_t>((v >> 32) & 0xFFFFu);
    return b;
}

// Exact O(1) water-filling Phase B contiguous task range [start_t, end_t) for core_idx.
template <uint32_t kRatio>
__aicore__ __forceinline__ void compute_phase_b_range(
    uint32_t core_idx,
    uint32_t total_gmm1_tasks,
    uint32_t total_gmm2_tasks,
    uint32_t& start_t,
    uint32_t& end_t
) {
    const uint32_t remA = total_gmm1_tasks % kNumAICores;
    const uint32_t num_light = kNumAICores - remA;
    const uint32_t my_ord = (core_idx + kNumAICores - remA) % kNumAICores;

    if (remA == 0 || total_gmm2_tasks <= num_light * kRatio) {
        if (my_ord >= num_light) {
            start_t = total_gmm2_tasks;
            end_t = total_gmm2_tasks;
        } else {
            const uint32_t base = total_gmm2_tasks / num_light;
            const uint32_t rem = total_gmm2_tasks % num_light;
            const uint32_t extra_before = my_ord < rem ? my_ord : rem;
            const uint32_t my_cnt = base + (my_ord < rem ? 1u : 0u);
            start_t = my_ord * base + extra_before;
            end_t = start_t + my_cnt;
        }
    } else {
        const uint32_t virt_total = total_gmm2_tasks + remA * kRatio;
        const uint32_t base = virt_total / kNumAICores;
        const uint32_t rem = virt_total % kNumAICores;
        const uint32_t extra_before = my_ord < rem ? my_ord : rem;
        const uint32_t heavy_before = my_ord > num_light ? (my_ord - num_light) : 0u;
        const uint32_t virt_cnt = base + (my_ord < rem ? 1u : 0u);
        const uint32_t my_cnt = (my_ord < num_light) ? virt_cnt : (virt_cnt - kRatio);
        start_t = my_ord * base + extra_before - heavy_before * kRatio;
        end_t = start_t + my_cnt;
    }
}

// Fast UB-based active block builder for AIV0/AIV1: 1 DMA load (3 KB) + 4-way zero skip
__aicore__ inline uint32_t build_active_blocks_ub(
    __gm__ const int64_t* expert_tokens,
    uint32_t num_experts,
    __ubuf__ int64_t* ub_counts,
    ActiveBlock* blocks,
    __ubuf__ uint64_t* ub_packed_out,
    uint64_t gen
) {
    const uint32_t load_bytes = aligned(num_experts * static_cast<uint32_t>(sizeof(int64_t)), 32u);
    copy_gm_to_ub(reinterpret_cast<__ubuf__ uint8_t*>(ub_counts),
                  const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(expert_tokens)),
                  1, load_bytes, load_bytes, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
    notify<PIPE_MTE2, PIPE_S>(kMetaLoadDone);
    wait<PIPE_MTE2, PIPE_S>(kMetaLoadDone);

    uint32_t num_blocks = 0;
    uint32_t row_offset = 0;
    uint32_t e = 0;
    for (; e + 4 <= num_experts; e += 4) {
        const uint64_t c0 = static_cast<uint64_t>(ub_counts[e]);
        const uint64_t c1 = static_cast<uint64_t>(ub_counts[e + 1]);
        const uint64_t c2 = static_cast<uint64_t>(ub_counts[e + 2]);
        const uint64_t c3 = static_cast<uint64_t>(ub_counts[e + 3]);
        if ((c0 | c1 | c2 | c3) == 0)
            continue;
        const uint32_t cs[4] = {
            static_cast<uint32_t>(c0), static_cast<uint32_t>(c1),
            static_cast<uint32_t>(c2), static_cast<uint32_t>(c3)};
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t cnt = cs[j];
            if (cnt == 0)
                continue;
            uint32_t rem = cnt;
            uint32_t cur = row_offset;
            while (rem > 0 && num_blocks < kMaxActiveBlocks) {
                const uint32_t chunk = rem < BLOCK_M ? rem : BLOCK_M;
                blocks[num_blocks].expert_id = static_cast<uint16_t>(e + j);
                blocks[num_blocks].row_start = static_cast<uint16_t>(cur);
                blocks[num_blocks].valid_m = static_cast<uint16_t>(chunk);
                if (ub_packed_out != nullptr) {
                    ub_packed_out[1 + num_blocks] = pack_block(
                        static_cast<uint16_t>(e + j), static_cast<uint16_t>(cur), static_cast<uint16_t>(chunk));
                }
                ++num_blocks;
                cur += chunk;
                rem -= chunk;
            }
            row_offset += cnt;
        }
    }
    for (; e < num_experts; ++e) {
        const uint32_t cnt = static_cast<uint32_t>(ub_counts[e]);
        if (cnt == 0)
            continue;
        uint32_t rem = cnt;
        uint32_t cur = row_offset;
        while (rem > 0 && num_blocks < kMaxActiveBlocks) {
            const uint32_t chunk = rem < BLOCK_M ? rem : BLOCK_M;
            blocks[num_blocks].expert_id = static_cast<uint16_t>(e);
            blocks[num_blocks].row_start = static_cast<uint16_t>(cur);
            blocks[num_blocks].valid_m = static_cast<uint16_t>(chunk);
            if (ub_packed_out != nullptr) {
                ub_packed_out[1 + num_blocks] = pack_block(
                    static_cast<uint16_t>(e), static_cast<uint16_t>(cur), static_cast<uint16_t>(chunk));
            }
            ++num_blocks;
            cur += chunk;
            rem -= chunk;
        }
        row_offset += cnt;
    }
    if (ub_packed_out != nullptr) {
        ub_packed_out[0] = (gen << 16) | static_cast<uint64_t>(num_blocks);
    }
    return num_blocks;
}

template <uint32_t kNumElements>
__simd_vf__ inline void vf_cast_fp4_to_fp8_scaled(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t kNumPackedBytesPerVector = sizeof(vector_int8_t) / 2;
    constexpr uint32_t kNumVectors = 8;
    static_assert((kNumElements / 2) % (kNumVectors * kNumPackedBytesPerVector) == 0);
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t shift_right, shift_left, fp8_mask;
    asc_duplicate_scalar(shift_right, static_cast<int8_t>(2));
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(shift_left), uint16_t{4});
    asc_duplicate_scalar(fp8_mask, static_cast<int8_t>(0x9c));

    auto src_ptr = reinterpret_cast<__ubuf__ int8_t*>(src);
    auto dst_ptr = dst;

    for (uint32_t packed_byte_idx = 0; packed_byte_idx < kNumElements / 2;
         packed_byte_idx += kNumVectors * kNumPackedBytesPerVector) {
        #pragma unroll
        for (uint32_t vector_idx = 0; vector_idx < kNumVectors; ++vector_idx) {
            vector_int8_t value;
            asc_loadalign_upsample_postupdate(value, src_ptr, kNumPackedBytesPerVector);
            asc_shiftleft(value, value, shift_left, mask);
            asc_shiftright(value, value, shift_right, mask);
            asc_and(value, value, fp8_mask, mask);
            asc_storealign_postupdate(dst_ptr, reinterpret_cast<vector_uint8_t&>(value), sizeof(vector_uint8_t), mask);
        }
    }
}

__simd_vf__ inline void vf_swiglu_quant_128(
    __ubuf__ bfloat16_t* input,
    __ubuf__ uint8_t* output_fp8,
    __ubuf__ int16_t* output_sf,
    uint32_t valid_m,
    float activation_clamp
) {
    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    const auto high_group_mask_b32 = asc_not(group_mask_b32, pair_mask_b32);

    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), 32u, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);

    auto row_ptr = input;
    auto dst_ptr = output_fp8;

    for (uint32_t m = 0; m < valid_m; ++m) {
        vector_bfloat16_t gate_up_bf16;
        asc_loadalign_postupdate(gate_up_bf16, row_ptr, BLOCK_N1);
        vector_float gate, up, value;
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate),
                  reinterpret_cast<vector_bfloat16_t&>(up),
                  zero_bf16, gate_up_bf16);

        asc_min_scalar(gate, gate, activation_clamp, pair_mask_b32);
        asc_min_scalar(up, up, activation_clamp, pair_mask_b32);
        asc_max_scalar(up, up, -activation_clamp, pair_mask_b32);

        asc_exp_sub(value, reinterpret_cast<vector_float&>(zero_bf16), gate, pair_mask_b32);
        asc_add_scalar(value, value, 1.0f, pair_mask_b32);
        asc_div(value, gate, value, pair_mask_b32);
        asc_mul(value, value, up, pair_mask_b32);

        vector_uint32_t bits0, bits1;
        asc_abs(reinterpret_cast<vector_float&>(bits0), value, pair_mask_b32);
        asc_reduce_max(bits1, bits0, high_group_mask_b32);
        asc_reduce_max(bits0, bits0, group_mask_b32);
        asc_duplicate(bits0, bits0, pair_mask_b32);
        asc_duplicate(bits1, bits1, pair_mask_b32);

        asc_select(bits0, bits0, bits1, group_mask_b32);
        asc_max_scalar(bits0, bits0, 0x38d1b717u, pair_mask_b32);
        asc_add_scalar(bits0, bits0, 0x001fffffu, pair_mask_b32);
        asc_and(bits0, bits0, exponent_mask, pair_mask_b32);
        asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits0),
                       reinterpret_cast<vector_int32_t&>(bits0), -0x04000000, pair_mask_b32);
        asc_min_scalar(bits0, bits0, 0x7f000000u, pair_mask_b32);

        vector_uint32_t inv_scale_bits;
        asc_sub(inv_scale_bits, inv_scale_bias, bits0, pair_mask_b32);
        asc_mul(value, value, reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);

        vector_fp8_e4m3fn_t value_fp8;
        asc_float2e4m3_rn_sat(value_fp8, value, pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_ptr),
                                    reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
        dst_ptr += 64;

        asc_shiftright_scalar(bits0, bits0, 23, pair_mask_b32);
        asc_gather(bits1, bits0, high_group_idx);
        vector_uint8_t packed_sf_half, unused_sf_half;
        asc_intlv(packed_sf_half, unused_sf_half,
                  reinterpret_cast<vector_uint8_t&>(bits0),
                  reinterpret_cast<vector_uint8_t&>(bits1));
        asc_storealign_1st(output_sf, reinterpret_cast<vector_int16_t&>(packed_sf_half), m);
    }
}

// Tail half-block SwiGLU+MXQuant for I=288 (n1_idx=4: 32 gate + 32 up -> 32 real FP8 + 32 zero FP8, high SF = 0x7F)
__simd_vf__ inline void vf_swiglu_quant_64(
    __ubuf__ bfloat16_t* input,
    __ubuf__ uint8_t* output_fp8,
    __ubuf__ int16_t* output_sf,
    uint32_t valid_m,
    float activation_clamp
) {
    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);

    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), 32u, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias, sf_hi_127;
    asc_duplicate_scalar(exponent_mask, 0x7f800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);
    asc_duplicate_scalar(sf_hi_127, 127u);

    auto row_ptr = input;
    auto dst_ptr = output_fp8;

    for (uint32_t m = 0; m < valid_m; ++m) {
        // Load 256B at 128B-aligned row_ptr (first 64 bf16 = [gate[0..31], up[0..31]]), advance by 64 bf16
        vector_bfloat16_t gate_up_bf16;
        asc_loadalign_postupdate(gate_up_bf16, row_ptr, BLOCK_N1_HALF);

        vector_float raw, unused_hi, up, value;
        asc_intlv(reinterpret_cast<vector_bfloat16_t&>(raw),
                  reinterpret_cast<vector_bfloat16_t&>(unused_hi),
                  zero_bf16, gate_up_bf16);
        // Move raw[32..63] (up[0..31]) into up[0..31]; raw[0..31] is gate[0..31]
        asc_gather(reinterpret_cast<vector_uint32_t&>(up),
                   reinterpret_cast<vector_uint32_t&>(raw),
                   high_group_idx);

        vector_float gate = raw;
        asc_min_scalar(gate, gate, activation_clamp, group_mask_b32);
        asc_min_scalar(up, up, activation_clamp, group_mask_b32);
        asc_max_scalar(up, up, -activation_clamp, group_mask_b32);

        asc_exp_sub(value, reinterpret_cast<vector_float&>(zero_bf16), gate, group_mask_b32);
        asc_add_scalar(value, value, 1.0f, group_mask_b32);
        asc_div(value, gate, value, group_mask_b32);
        asc_mul(value, value, up, group_mask_b32);

        vector_uint32_t bits0;
        asc_abs(reinterpret_cast<vector_float&>(bits0), value, group_mask_b32);
        asc_reduce_max(bits0, bits0, group_mask_b32);
        asc_duplicate(bits0, bits0, pair_mask_b32);
        asc_max_scalar(bits0, bits0, 0x38d1b717u, pair_mask_b32);
        asc_add_scalar(bits0, bits0, 0x001fffffu, pair_mask_b32);
        asc_and(bits0, bits0, exponent_mask, pair_mask_b32);
        asc_add_scalar(reinterpret_cast<vector_int32_t&>(bits0),
                       reinterpret_cast<vector_int32_t&>(bits0), -0x04000000, pair_mask_b32);
        asc_min_scalar(bits0, bits0, 0x7f000000u, pair_mask_b32);

        vector_uint32_t inv_scale_bits;
        asc_sub(inv_scale_bits, inv_scale_bias, bits0, pair_mask_b32);
        asc_mul(value, value, reinterpret_cast<vector_float&>(inv_scale_bits), group_mask_b32);
        // Zero lanes 32..63 so padded columns [288..319] are exact +0.0 FP8
        asc_select(value, value, reinterpret_cast<vector_float&>(zero_bf16), group_mask_b32);

        vector_fp8_e4m3fn_t value_fp8;
        asc_float2e4m3_rn_sat(value_fp8, value, pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(dst_ptr),
                                    reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
        dst_ptr += 64;

        asc_shiftright_scalar(bits0, bits0, 23, pair_mask_b32);
        vector_uint8_t packed_sf_half, unused_sf_half;
        asc_intlv(packed_sf_half, unused_sf_half,
                  reinterpret_cast<vector_uint8_t&>(bits0),
                  reinterpret_cast<vector_uint8_t&>(sf_hi_127));
        asc_storealign_1st(output_sf, reinterpret_cast<vector_int16_t&>(packed_sf_half), m);
    }
}

template <uint32_t kHidden, uint32_t kIntermediate>
__aicore__ inline void aiv0_pipeline(
    __gm__ const int64_t* expert_tokens,
    uint32_t num_experts,
    uint32_t core_idx,
    __gm__ const uint8_t* w13_data,
    __gm__ const uint8_t* w2_data,
    __gm__ uint64_t* meta_buf
) {
    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>(); // 32
    constexpr uint32_t kPaddedI = aligned(kIntermediate, 64u);          // 320 for both I=320 and I=288
    constexpr bool kHasHalfN1Tail = (kIntermediate % 64u == 32u);       // true for I=288
    constexpr uint32_t kNumN1Blocks = kPaddedI / (BLOCK_N1 / 2);        // 5
    constexpr uint32_t kNumN2Blocks = kHidden / BLOCK_N2;               // 20
    constexpr uint32_t kL1BSlotBytes = BLOCK_N2 * kPaddedI;             // 80 KiB (shared stride A & B)
    constexpr uintptr_t kL1BBase = kNumL1AStages * BLOCK_M * BLOCK_K1;  // 48 KiB

    // Phase A UB: 4 x 32 KiB FP4 (128 KiB) + 2 x 64 KiB NZ (128 KiB) = 256 KiB
    constexpr ub_ptr<uint8_t> ub_fp4_a(1, BLOCK_N1 * BLOCK_K1 / 2, 0);
    constexpr ub_ptr<uint8_t> ub_nz_a(1, BLOCK_N1 * BLOCK_K1, ub_fp4_a.offset(kNumFP4StagesA));
    static_assert(ub_nz_a.offset(kNumNZStagesA) <= UBSizeBytes, "AIV0 Phase A UB overflow");

    // Phase B UB:
    //   I=320: 2 x 40 KiB FP4 + 2 x 80 KiB NZ = 240 KiB <= 256 KiB
    //   I=288: 3 x 36 KiB FP4 + 2 x 72 KiB NZ = 252 KiB <= 256 KiB (3 deep FP4 stages + 2 NZ stages!)
    constexpr uint32_t kW2FP4Bytes = BLOCK_N2 * kIntermediate / 2;
    constexpr uint32_t kW2NZBytes = BLOCK_N2 * kIntermediate;
    constexpr uint32_t kNumNZStagesB = 2;
    constexpr uint32_t kNumFP4StagesB = (UBSizeBytes - kNumNZStagesB * kW2NZBytes) / kW2FP4Bytes;
    static_assert(kNumFP4StagesB >= 2 && kNumFP4StagesB <= 4, "Invalid Phase B FP4 stage count");
    constexpr ub_ptr<uint8_t> ub_fp4_b(1, kW2FP4Bytes, 0);
    constexpr ub_ptr<uint8_t> ub_nz_b(1, kW2NZBytes, ub_fp4_b.offset(kNumFP4StagesB));
    static_assert(ub_nz_b.offset(kNumNZStagesB) <= UBSizeBytes, "AIV0 Phase B UB overflow");

    // Step 0: Increment per-core monotonic generation + fast UB metadata scan
    auto my_gen_ptr = meta_buf + kGenAiv0Offset + static_cast<uint64_t>(core_idx) * 16;
    const uint64_t gen = asc_load_dev(my_gen_ptr) + 1;
    asc_store_dev(my_gen_ptr, gen);

    ActiveBlock blocks[kMaxActiveBlocks];
    auto ub_counts = reinterpret_cast<__ubuf__ int64_t*>(ub_fp4_a[0].ptr());
    auto ub_packed = reinterpret_cast<__ubuf__ uint64_t*>(ub_fp4_a[1].ptr());
    const uint32_t num_blocks = build_active_blocks_ub(
        expert_tokens, num_experts, ub_counts, blocks, ub_packed, gen);

    asc_sync_data_barrier(DSB_UB);
    notify<PIPE_S, PIPE_MTE3>(kMetaPackDone);
    wait<PIPE_S, PIPE_MTE3>(kMetaPackDone);
    const uint32_t meta_bytes = aligned((1 + num_blocks) * static_cast<uint32_t>(sizeof(uint64_t)), 32u);
    auto my_meta = meta_buf + kPerCoreMetaOffset + static_cast<uint64_t>(core_idx) * kMetaStrideU64;
    copy_ub_to_gm(reinterpret_cast<__gm__ uint8_t*>(my_meta),
                  reinterpret_cast<__ubuf__ uint8_t*>(ub_packed),
                  1, meta_bytes, meta_bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
    notify<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
    wait<PIPE_MTE3, PIPE_S>(kMetaStoreDone);
    asc_sync_data_barrier(DSB_DDR);
    notify_intra_block<PIPE_S, 0>(kMetaReady);

    if (num_blocks == 0)
        return;

    notify<PIPE_V, PIPE_MTE2, kNumFP4StagesA>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStagesA>(kNZEmpty);

    uint32_t fp4_s = 0, nz_s = 0, l1b_s = 0;

    // ===== Phase A: GMM1 weights =====
    const uint32_t total_gmm1_tasks = num_blocks * kNumN1Blocks;
    constexpr uint64_t kW13FullBlockBytes = static_cast<uint64_t>(BLOCK_N1) * (kHidden / 2);
    constexpr uint64_t kW13ExpertBytes = static_cast<uint64_t>(2 * kIntermediate) * (kHidden / 2);

    for (uint32_t t = core_idx; t < total_gmm1_tasks; t += kNumAICores) {
        const uint32_t b_idx = t / kNumN1Blocks;
        const uint32_t n1_idx = t % kNumN1Blocks;
        const uint32_t e_id = blocks[b_idx].expert_id;
        const bool is_tail = kHasHalfN1Tail && (n1_idx == kNumN1Blocks - 1);
        const auto w_ptr = w13_data + static_cast<uint64_t>(e_id) * kW13ExpertBytes +
                           static_cast<uint64_t>(n1_idx) * kW13FullBlockBytes;

        if (is_tail) {
            for (uint32_t k_idx = 0; k_idx < kHidden; k_idx += BLOCK_K1) {
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_s);
                copy_gm_to_ub(ub_fp4_a[fp4_s].ptr(),
                              const_cast<__gm__ uint8_t*>(w_ptr + static_cast<uint64_t>(k_idx) * BLOCK_N1_HALF / 2),
                              1, BLOCK_K1 * BLOCK_N1_HALF / 2, BLOCK_K1 * BLOCK_N1_HALF / 2,
                              asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_s);

                wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_s);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_s);
                vf_cast_fp4_to_fp8_scaled<BLOCK_N1_HALF * BLOCK_K1>(ub_fp4_a[fp4_s].ptr(), ub_nz_a[nz_s].ptr());
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_s);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_s);

                wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_s);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_s);
                auto l1b_dst = reinterpret_cast<__cbuf__ uint8_t*>(kL1BBase + l1b_s * kL1BSlotBytes);
                asc_copy_ub2l1(l1b_dst, ub_nz_a[nz_s].ptr(), BLOCK_K1 / FRAC_K, BLOCK_N1_HALF, 0, 0);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_s);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_s);

                fp4_s = (fp4_s + 1) % kNumFP4StagesA;
                nz_s = (nz_s + 1) % kNumNZStagesA;
                l1b_s = (l1b_s + 1) % kNumL1BStages;
            }
        } else {
            for (uint32_t k_idx = 0; k_idx < kHidden; k_idx += BLOCK_K1) {
                wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_s);
                copy_gm_to_ub(ub_fp4_a[fp4_s],
                              const_cast<__gm__ uint8_t*>(w_ptr + static_cast<uint64_t>(k_idx) * BLOCK_N1 / 2),
                              BLOCK_K1 * BLOCK_N1 / 2, asc_load_l2_cache_mode::NOTALLOC_KEEP);
                notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_s);

                wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_s);
                wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_s);
                vf_cast_fp4_to_fp8_scaled<BLOCK_N1 * BLOCK_K1>(ub_fp4_a[fp4_s].ptr(), ub_nz_a[nz_s].ptr());
                notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_s);
                notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_s);

                wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_s);
                wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_s);
                auto l1b_dst = reinterpret_cast<__cbuf__ uint8_t*>(kL1BBase + l1b_s * kL1BSlotBytes);
                asc_copy_ub2l1(l1b_dst, ub_nz_a[nz_s].ptr(), BLOCK_K1 / FRAC_K, BLOCK_N1, 0, 0);
                notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_s);
                notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_s);

                fp4_s = (fp4_s + 1) % kNumFP4StagesA;
                nz_s = (nz_s + 1) % kNumNZStagesA;
                l1b_s = (l1b_s + 1) % kNumL1BStages;
            }
        }
    }

    // Drain ONLY local AIV0 UB before switching UB layout to Phase B (NO cross-core barrier, NO L1B drain!)
    wait<PIPE_V, PIPE_MTE2, kNumFP4StagesA>(kFP4Empty);
    wait<PIPE_MTE3, PIPE_V, kNumNZStagesA>(kNZEmpty);

    // ===== Phase B: GMM2 weights (single-shot contiguous HBM load, water-filled range) =====
    const uint32_t total_gmm2_tasks = num_blocks * kNumN2Blocks;
    uint32_t start_t = 0, end_t = 0;
    compute_phase_b_range<8>(core_idx, total_gmm1_tasks, total_gmm2_tasks, start_t, end_t);

    notify<PIPE_V, PIPE_MTE2, kNumFP4StagesB>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStagesB>(kNZEmpty);
    fp4_s = 0;
    nz_s = 0;

    constexpr uint64_t kW2BlockBytes = static_cast<uint64_t>(BLOCK_N2) * (kIntermediate / 2);
    for (uint32_t t = start_t; t < end_t; ++t) {
        const uint32_t b_idx = t / kNumN2Blocks;
        const uint32_t n2_idx = t % kNumN2Blocks;
        const uint32_t e_id = blocks[b_idx].expert_id;
        const auto w_ptr = w2_data + (static_cast<uint64_t>(e_id) * kNumN2Blocks + n2_idx) * kW2BlockBytes;

        wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_s);
        copy_gm_to_ub(ub_fp4_b[fp4_s], const_cast<__gm__ uint8_t*>(w_ptr),
                      kW2FP4Bytes, asc_load_l2_cache_mode::NOTALLOC_KEEP);
        notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_s);

        wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_s);
        wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_s);
        vf_cast_fp4_to_fp8_scaled<BLOCK_N2 * kIntermediate>(ub_fp4_b[fp4_s].ptr(), ub_nz_b[nz_s].ptr());
        notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_s);
        notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_s);

        wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_s);
        wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_s);
        auto l1b_dst = reinterpret_cast<__cbuf__ uint8_t*>(kL1BBase + l1b_s * kL1BSlotBytes);
        // For I=288: copies 9 K-blocks (72 KiB), leaving the pre-zeroed 10th K-block [72..80 KiB) untouched!
        asc_copy_ub2l1(l1b_dst, ub_nz_b[nz_s].ptr(), kIntermediate / FRAC_K, BLOCK_N2, 0, 0);
        notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_s);
        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_s);

        fp4_s = (fp4_s + 1) % kNumFP4StagesB;
        nz_s = (nz_s + 1) % kNumNZStagesB;
        l1b_s = (l1b_s + 1) % kNumL1BStages;
    }

    asc_sync_pipe(PIPE_MTE3);
}

template <uint32_t kHidden, uint32_t kIntermediate>
__aicore__ inline void aiv1_pipeline(
    __gm__ const int64_t* expert_tokens,
    uint32_t num_experts,
    uint32_t core_idx,
    __gm__ uint8_t* inter_fp8,
    __gm__ int16_t* inter_sf,
    __gm__ uint64_t* meta_buf,
    float activation_clamp
) {
    constexpr uint32_t kPaddedI = aligned(kIntermediate, 64u);
    constexpr bool kHasHalfN1Tail = (kIntermediate % 64u == 32u);
    constexpr uint32_t kNumN1Blocks = kPaddedI / (BLOCK_N1 / 2); // 5

    constexpr ub_ptr<bfloat16_t> ub_accum(BLOCK_M, BLOCK_N1, 0);
    constexpr ub_ptr<int16_t> ub_sf(1, 64, ub_accum.offset(kNumEpiStages));
    constexpr uintptr_t kCountsOffset = aligned(ub_sf.offset(kNumEpiStages), 32u);
    static_assert(kCountsOffset + kMaxExperts * sizeof(int64_t) <= UBSizeBytes, "AIV1 UB overflow");

    auto my_gen_ptr = meta_buf + kGenAiv1Offset + static_cast<uint64_t>(core_idx) * 16;
    const uint64_t gen = asc_load_dev(my_gen_ptr) + 1;
    asc_store_dev(my_gen_ptr, gen);

    ActiveBlock blocks[kMaxActiveBlocks];
    auto ub_counts = reinterpret_cast<__ubuf__ int64_t*>(kCountsOffset);
    const uint32_t num_blocks = build_active_blocks_ub(
        expert_tokens, num_experts, ub_counts, blocks, nullptr, gen);
    if (num_blocks == 0)
        return;

    notify_intra_block<PIPE_MTE3, 1, kNumEpiStages>(kLinear1Empty);

    auto ready_flags = meta_buf + kReadyFlagsOffset;
    const uint32_t total_gmm1_tasks = num_blocks * kNumN1Blocks;
    uint32_t stage = 0;

    for (uint32_t t = core_idx; t < total_gmm1_tasks; t += kNumAICores) {
        const uint32_t b_idx = t / kNumN1Blocks;
        const uint32_t n1_idx = t % kNumN1Blocks;
        const uint32_t valid_m = blocks[b_idx].valid_m;
        const bool is_tail = kHasHalfN1Tail && (n1_idx == kNumN1Blocks - 1);

        wait_intra_block<PIPE_V, 1>(kLinear1Full, stage);

        auto ub_in = ub_accum[stage].ptr();
        auto ub_out_fp8 = reinterpret_cast<__ubuf__ uint8_t*>(ub_in);
        auto ub_out_sf = ub_sf[stage].ptr();
        if (is_tail) {
            vf_swiglu_quant_64(ub_in, ub_out_fp8, ub_out_sf, valid_m, activation_clamp);
        } else {
            vf_swiglu_quant_128(ub_in, ub_out_fp8, ub_out_sf, valid_m, activation_clamp);
        }

        notify<PIPE_V, PIPE_MTE3>(kQuantFull);
        wait<PIPE_V, PIPE_MTE3>(kQuantFull);

        auto dst_fp8 = inter_fp8 + (static_cast<uint64_t>(b_idx) * kNumN1Blocks + n1_idx) * (BLOCK_M * 64);
        auto dst_sf = inter_sf + (static_cast<uint64_t>(b_idx) * kNumN1Blocks + n1_idx) * 64;

        copy_ub_to_gm(dst_fp8, ub_out_fp8, valid_m, 64, 64, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
        copy_ub_to_gm(dst_sf, ub_out_sf, 1, valid_m, 64 * sizeof(int16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);

        // Wait on PIPE_S for PIPE_MTE3 to complete, then DSB_DDR before publishing ready flag!
        notify<PIPE_MTE3, PIPE_S>(kInterStoreDone);
        notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage);
        wait<PIPE_MTE3, PIPE_S>(kInterStoreDone);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(ready_flags + (static_cast<uint64_t>(b_idx) * kNumN1Blocks + n1_idx) * 16, gen);
        asc_sync_data_barrier(DSB_DDR);

        stage = (stage + 1) % kNumEpiStages;
    }
}

template <uint32_t kHidden, uint32_t kIntermediate>
__aicore__ inline void aic_pipeline(
    uint32_t core_idx,
    __gm__ const float8_e4m3_t* x_data,
    __gm__ const int16_t* x_sf,
    __gm__ const int16_t* w13_sf,
    __gm__ const int16_t* w2_sf,
    __gm__ uint8_t* inter_fp8,
    __gm__ int16_t* inter_sf,
    __gm__ uint64_t* meta_buf,
    __gm__ bfloat16_t* output
) {
    constexpr uint32_t kPaddedI = aligned(kIntermediate, 64u);          // 320
    constexpr bool kHasHalfN1Tail = (kIntermediate % 64u == 32u);       // true for I=288
    constexpr uint32_t kNumN1Blocks = kPaddedI / (BLOCK_N1 / 2);        // 5
    constexpr uint32_t kNumN2Blocks = kHidden / BLOCK_N2;               // 20
    constexpr uint32_t kNumH_SFPairs = kHidden / MX_SF_DIVISOR;         // 80
    constexpr uint32_t kNumI_SFPairs = kPaddedI / MX_SF_DIVISOR;        // 5
    constexpr uint32_t kL1BSlotBytes = BLOCK_N2 * kPaddedI;             // 80 KiB

    wait_intra_block<PIPE_S, 0>(kMetaReady);
    auto my_meta = meta_buf + kPerCoreMetaOffset + static_cast<uint64_t>(core_idx) * kMetaStrideU64;
    const uint64_t header = asc_load_dev(my_meta);
    const uint32_t num_blocks = static_cast<uint32_t>(header & 0xFFFFu);
    const uint64_t gen = header >> 16;
    if (num_blocks == 0)
        return;

    // L1 layout (total 446 KiB <= 512 KiB, disjoint Phase A & Phase B buffers -> ZERO Phase A->B flush!):
    //   [0, 48 KiB)     : l1a_gmm1 (3 x 16 KiB)
    //   [48, 288 KiB)   : l1b shared 3 x 80 KiB slots (for I=288, tail [72..80 KiB) pre-zeroed ONCE!)
    //   [288, 320 KiB)  : l1_sfa_gmm1 (4 x 5 KiB = 20 KiB)
    //   [320, 400 KiB)  : l1_sfb_gmm1 (4 x 20 KiB = 80 KiB)
    //   [400, 430 KiB)  : l1a_gmm2 (3 x 10 KiB)
    //   [432, 436 KiB)  : l1_sfa_gmm2 (3 x 320 B)
    //   [436, 446 KiB)  : l1_sfb_gmm2 (4 x 2.5 KiB = 10 KiB)
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a_gmm1(BLOCK_M, BLOCK_K1, 0);
    constexpr uintptr_t kL1BBase = l1a_gmm1.offset(kNumL1AStages); // 48 KiB
    constexpr uintptr_t kL1SFABase = kL1BBase + kNumL1BStages * kL1BSlotBytes; // 288 KiB
    constexpr l1_ptr<int16_t> l1_sfa_gmm1(BLOCK_M, kNumH_SFPairs, kL1SFABase);
    constexpr uintptr_t kL1SFBBase = 320 * 1024;
    constexpr l1_ptr<int16_t> l1_sfb_gmm1(BLOCK_N1, kNumH_SFPairs, kL1SFBBase);

    constexpr uintptr_t kL1AGmm2Base = 400 * 1024;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a_gmm2(BLOCK_M, kPaddedI, kL1AGmm2Base);
    constexpr uintptr_t kL1SFAGmm2Base = 432 * 1024;
    constexpr l1_ptr<int16_t> l1_sfa_gmm2(BLOCK_M, kNumI_SFPairs, kL1SFAGmm2Base);
    constexpr uintptr_t kL1SFBGmm2Base = 436 * 1024;
    constexpr l1_ptr<int16_t> l1_sfb_gmm2(BLOCK_N2, kNumI_SFPairs, kL1SFBGmm2Base);
    static_assert(l1_sfb_gmm2.offset(kNumSFStages) <= L1SizeBytes, "AIC L1 overflow");

    // For I=288: pre-zero the 10th K-block [72..80 KiB) of all 3 L1B slots ONCE at startup (~25 ns total).
    // Neither Phase A (writes <=64 KiB) nor Phase B (writes 72 KiB) ever overwrites [72..80 KiB)!
    if constexpr (kIntermediate < kPaddedI) {
        #pragma unroll
        for (uint32_t s = 0; s < kNumL1BStages; ++s) {
            auto tail_ptr = reinterpret_cast<__cbuf__ int16_t*>(
                kL1BBase + s * kL1BSlotBytes + (kIntermediate / 32u) * BLOCK_N2 * 32u);
            fill_l1(tail_ptr, static_cast<int16_t>(0),
                    /* num_rows */ (kPaddedI - kIntermediate) / 32u,
                    /* col_blks_32b */ BLOCK_N2,
                    /* dst_gap_32b */ 0);
        }
        notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, 0);
        wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, 0);
    }

    constexpr ub_ptr<bfloat16_t> ub_accum(BLOCK_M, BLOCK_N1, 0);

    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);
    notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);

    uint32_t l1a_s = 0, l1b_s = 0, sf_s = 0;
    uint32_t l0a_s = 0, l0b_s = 0;
    uint32_t epi_s = 0;

    // ===== Phase A: GMM1 =====
    const uint32_t total_gmm1_tasks = num_blocks * kNumN1Blocks;
    constexpr uint64_t kW13SfExpertElems = static_cast<uint64_t>(2 * kIntermediate) * kNumH_SFPairs;
    constexpr uint32_t kL1SFBSlotBytes = BLOCK_N1 * kNumH_SFPairs * sizeof(int16_t);
    constexpr l0a_ptr<float8_e4m3_t> l0a(BLOCK_M, MAD_K1);
    constexpr l0c_ptr<float> l0c(BLOCK_M, BLOCK_N1); // 16 KiB/slot; double-buffered via epi_s (32 KiB)

    for (uint32_t t = core_idx; t < total_gmm1_tasks; t += kNumAICores) {
        const uint32_t b_idx = t / kNumN1Blocks;
        const uint32_t n1_idx = t % kNumN1Blocks;
        const bool is_tail = kHasHalfN1Tail && (n1_idx == kNumN1Blocks - 1);
        const uint32_t cur_n1 = is_tail ? BLOCK_N1_HALF : BLOCK_N1;

        const ActiveBlock blk = unpack_block(asc_load_dev(my_meta + 1 + b_idx));
        const uint32_t e_id = blk.expert_id;
        const uint32_t row_start = blk.row_start;
        const uint32_t valid_m = blk.valid_m;
        const uint32_t aligned_m = aligned(valid_m, FRAC_MN);

        const l1_ptr<int16_t> l1_sfb_cur(cur_n1, kNumH_SFPairs, kL1SFBBase + sf_s * kL1SFBSlotBytes);
        wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_s);
        copy_gm_to_l1_mx(l1_sfa_gmm1[sf_s],
                         gm_ptr<int16_t, Major::K>(kNumH_SFPairs, reinterpret_cast<uintptr_t>(x_sf + static_cast<uint64_t>(row_start) * kNumH_SFPairs)),
                         valid_m, kNumH_SFPairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
        const uint64_t sfb_off = static_cast<uint64_t>(e_id) * kW13SfExpertElems +
                                 static_cast<uint64_t>(n1_idx) * kNumH_SFPairs * BLOCK_N1;
        copy_gm_to_l1_mx(l1_sfb_cur,
                         gm_ptr<int16_t, Major::MN>(cur_n1, reinterpret_cast<uintptr_t>(w13_sf + sfb_off)),
                         cur_n1, kNumH_SFPairs, asc_load_l2_cache_mode::NOTALLOC_KEEP);
        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_s);

        const auto l0c_mad = l0c[epi_s].as_mad_aligned(aligned_m, cur_n1);

        for (uint32_t k_idx = 0; k_idx < kHidden; k_idx += BLOCK_K1) {
            wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_s);
            copy_gm_to_l1(l1a_gmm1[l1a_s],
                          gm_ptr<float8_e4m3_t, Major::K>(kHidden, reinterpret_cast<uintptr_t>(x_data + static_cast<uint64_t>(row_start) * kHidden + k_idx)),
                          valid_m, BLOCK_K1, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1a_s);

            wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1a_s);
            wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1b_s);
            if (k_idx == 0)
                wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_s);

            const l1_ptr<float8_e4m3_t, Major::K> l1b_cur(cur_n1, BLOCK_K1, kL1BBase + l1b_s * kL1BSlotBytes);

            for (uint32_t k_mad = 0; k_mad < BLOCK_K1; k_mad += MAD_K1) {
                const uint32_t sf_pair = (k_idx + k_mad) / MX_SF_DIVISOR;
                const bool is_first_k = (k_idx + k_mad == 0);
                const bool is_last_k = (k_idx + k_mad + MAD_K1 == kHidden);
                const auto l0a_mad = l0a[l0a_s].as_mad_aligned(aligned_m, MAD_K1);
                const l0b_ptr<float8_e4m3_t> l0b_stage(cur_n1, MAD_K1, l0b_s * (L0BSizeBytes / kNumL0Stages));

                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
                copy_l1_to_l0a(l0a_mad, l1a_gmm1[l1a_s], 0, k_mad);
                copy_l1_to_l0a_mx(l0a_mad, l1_sfa_gmm1[sf_s], 0, sf_pair, MAD_K1);
                copy_l1_to_l0b(l0b_stage, l1b_cur, 0, k_mad);
                copy_l1_to_l0b_mx(l0b_stage, l1_sfb_cur, 0, sf_pair, MAD_K1);
                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_s);
                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_s);

                mad(l0c_mad, l0a_mad, l0b_stage, aligned_m, cur_n1, MAD_K1,
                    is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    is_first_k);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);

                if (is_last_k) {
                    wait_intra_block<PIPE_FIX, 1>(kLinear1Empty, epi_s);
                    const ub_ptr<bfloat16_t> ub_dst(BLOCK_M, cur_n1, epi_s * BLOCK_M * BLOCK_N1 * sizeof(bfloat16_t));
                    copy_l0c_to_ub(ub_dst, l0c_mad, valid_m, cur_n1,
                                   asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                    notify_intra_block<PIPE_FIX, 1>(kLinear1Full, epi_s);
                    epi_s = (epi_s + 1) % kNumEpiStages;
                }

                l0a_s = (l0a_s + 1) % kNumL0Stages;
                l0b_s = (l0b_s + 1) % kNumL0Stages;
            }

            notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1b_s);
            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_s);
            l1a_s = (l1a_s + 1) % kNumL1AStages;
            l1b_s = (l1b_s + 1) % kNumL1BStages;
        }
        notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_s);
        sf_s = (sf_s + 1) % kNumSFStages;
    }

    // ===== Phase B: GMM2 (ZERO Phase A->B flush: disjoint L1 & L0C buffers, seamless sf_s/l1b_s!) =====
    const uint32_t total_gmm2_tasks = num_blocks * kNumN2Blocks;
    uint32_t start_t = 0, end_t = 0;
    compute_phase_b_range<8>(core_idx, total_gmm1_tasks, total_gmm2_tasks, start_t, end_t);

    if (start_t < end_t) {
        constexpr uint32_t kTailK = kPaddedI - BLOCK_K2; // 64 (for I=288, cols 288..319 are 0.0 in both A & B!)
        constexpr l0a_ptr<float8_e4m3_t> l0a_k256(BLOCK_M, BLOCK_K2);
        constexpr l0b_ptr<float8_e4m3_t> l0b_k256(MAD_N2, BLOCK_K2);
        constexpr l0c_ptr<float> l0c_gmm2(BLOCK_M, MAD_N2, 32 * 1024);

        auto ready_flags = meta_buf + kReadyFlagsOffset;
        uint32_t cur_b_idx = ~0u;
        uint32_t l1a_b_s = l1a_s;
        uint32_t l0c_b_s = 0;
        ActiveBlock cur_blk{0, 0, 0};
        uint32_t cur_aligned_m = 16;

        for (uint32_t t = start_t; t < end_t; ++t) {
            const uint32_t b_idx = t / kNumN2Blocks;
            const uint32_t n2_idx = t % kNumN2Blocks;

            if (b_idx != cur_b_idx) {
                if (cur_b_idx != ~0u) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_b_s);
                    l1a_b_s = (l1a_b_s + 1) % kNumL1AStages;
                }
                cur_b_idx = b_idx;
                cur_blk = unpack_block(asc_load_dev(my_meta + 1 + b_idx));
                cur_aligned_m = aligned(cur_blk.valid_m, FRAC_MN);

                for (uint32_t j = 0; j < kNumN1Blocks; ++j) {
                    while (asc_load_dev(ready_flags + (static_cast<uint64_t>(b_idx) * kNumN1Blocks + j) * 16) < gen) {}
                }
                asc_sync_data_barrier(DSB_DDR);

                wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_b_s);
                for (uint32_t n1 = 0; n1 < kNumN1Blocks; ++n1) {
                    const auto src_fp8 = inter_fp8 + (static_cast<uint64_t>(b_idx) * kNumN1Blocks + n1) * (BLOCK_M * 64);
                    copy_gm_to_l1(l1a_gmm2[l1a_b_s].offset_bytes(n1 * 2 * BLOCK_M * 32),
                                  gm_ptr<float8_e4m3_t, Major::K>(64, reinterpret_cast<uintptr_t>(src_fp8)),
                                  cur_blk.valid_m, 64, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                }
                const auto src_sfa = inter_sf + static_cast<uint64_t>(b_idx) * kNumN1Blocks * 64;
                copy_gm_to_l1_mx(l1_sfa_gmm2[l1a_b_s],
                                 gm_ptr<int16_t, Major::MN>(64, reinterpret_cast<uintptr_t>(src_sfa)),
                                 cur_blk.valid_m, kNumI_SFPairs, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1a_b_s);
                wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1a_b_s);
            }

            wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_s);
            const uint64_t sfb_off = (static_cast<uint64_t>(cur_blk.expert_id) * kNumN2Blocks + n2_idx) * kNumI_SFPairs * BLOCK_N2;
            copy_gm_to_l1_mx(l1_sfb_gmm2[sf_s],
                             gm_ptr<int16_t, Major::MN>(BLOCK_N2, reinterpret_cast<uintptr_t>(w2_sf + sfb_off)),
                             BLOCK_N2, kNumI_SFPairs, asc_load_l2_cache_mode::NOTALLOC_KEEP);
            notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_s);

            wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1b_s);
            wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_s);

            const l1_ptr<float8_e4m3_t, Major::K> l1b_cur(BLOCK_N2, kPaddedI, kL1BBase + l1b_s * kL1BSlotBytes);
            const uint32_t l0c_base = l0c_b_s * 2;

            // ---- K chunk 0: k=0..255 ----
            const auto l0a_mad0 = l0a_k256[l0a_s].as_mad_aligned(cur_aligned_m, BLOCK_K2);
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
            copy_l1_to_l0a(l0a_mad0, l1a_gmm2[l1a_b_s], 0, 0);
            copy_l1_to_l0a_mx(l0a_mad0, l1_sfa_gmm2[l1a_b_s], 0, 0, BLOCK_K2);

            for (uint32_t nh = 0; nh < 2; ++nh) {
                const uint32_t n_off = nh * MAD_N2;
                const auto l0c_mad = l0c_gmm2[l0c_base + nh].as_mad_aligned(cur_aligned_m, MAD_N2);
                if (nh > 0)
                    wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
                const auto l0b_stage = l0b_k256[l0b_s];
                copy_l1_to_l0b(l0b_stage, l1b_cur, n_off, 0);
                copy_l1_to_l0b_mx(l0b_stage, l1_sfb_gmm2[sf_s], n_off, 0, BLOCK_K2);
                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_s);
                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_s);
                mad(l0c_mad, l0a_mad0, l0b_stage, cur_aligned_m, MAD_N2, BLOCK_K2,
                    asc_unit_flag_mode::ENABLE_KEEP, /* clear_C = */ true);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
                l0b_s = (l0b_s + 1) % kNumL0Stages;
            }
            l0a_s = (l0a_s + 1) % kNumL0Stages;

            // ---- K chunk 1: k=256..319 ----
            const auto l0a_mad1 = l0a_k256[l0a_s].as_mad_aligned(cur_aligned_m, kTailK);
            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
            copy_l1_to_l0a(l0a_mad1, l1a_gmm2[l1a_b_s], 0, BLOCK_K2);
            copy_l1_to_l0a_mx(l0a_mad1, l1_sfa_gmm2[l1a_b_s], 0, BLOCK_K2 / MX_SF_DIVISOR, kTailK);

            for (uint32_t nh = 0; nh < 2; ++nh) {
                const uint32_t n_off = nh * MAD_N2;
                const auto l0c_mad = l0c_gmm2[l0c_base + nh].as_mad_aligned(cur_aligned_m, MAD_N2);
                if (nh > 0)
                    wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
                const auto l0b_stage = l0b_ptr<float8_e4m3_t>(MAD_N2, kTailK, l0b_s * (L0BSizeBytes / kNumL0Stages));
                copy_l1_to_l0b(l0b_stage, l1b_cur, n_off, BLOCK_K2);
                copy_l1_to_l0b_mx(l0b_stage, l1_sfb_gmm2[sf_s], n_off, BLOCK_K2 / MX_SF_DIVISOR, kTailK);
                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_s);
                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_s);
                mad(l0c_mad, l0a_mad1, l0b_stage, cur_aligned_m, MAD_N2, kTailK,
                    asc_unit_flag_mode::ENABLE_UPDATE, /* clear_C = */ false);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_s);
                l0b_s = (l0b_s + 1) % kNumL0Stages;

                copy_l0c_to_gm(output + static_cast<uint64_t>(cur_blk.row_start) * kHidden + n2_idx * BLOCK_N2 + n_off,
                               l0c_mad, cur_blk.valid_m, MAD_N2, kHidden, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM);
            }
            l0a_s = (l0a_s + 1) % kNumL0Stages;
            l0c_b_s ^= 1u;

            notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1b_s);
            l1b_s = (l1b_s + 1) % kNumL1BStages;

            notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_s);
            sf_s = (sf_s + 1) % kNumSFStages;
        }
        if (cur_b_idx != ~0u) {
            notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1a_b_s);
        }
    }

    asc_sync_pipe(PIPE_FIX);
    asc_sync_data_barrier(DSB_DDR);
}

} // namespace tp_megamoe

namespace tp_megamoe {

template <uint32_t kHidden, uint32_t kInter>
__aicore__ __forceinline__ void launch_tp_moe_fused_mlp(
    GM_ADDR x,
    GM_ADDR x_sf,
    GM_ADDR expert_tokens,
    GM_ADDR w13,
    GM_ADDR w13_sf,
    GM_ADDR w2,
    GM_ADDR w2_sf,
    GM_ADDR inter_fp8,
    GM_ADDR inter_sf,
    GM_ADDR meta_buf,
    GM_ADDR output,
    uint32_t num_experts,
    float activation_clamp)
{
    asc_init();
    uint32_t core_idx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    if ASCEND_IS_AIV {
        core_idx >>= 1;
    }
    if ASCEND_IS_AIC {
        aic_pipeline<kHidden, kInter>(
            core_idx,
            reinterpret_cast<__gm__ const float8_e4m3_t*>(x),
            reinterpret_cast<__gm__ const int16_t*>(x_sf),
            reinterpret_cast<__gm__ const int16_t*>(w13_sf),
            reinterpret_cast<__gm__ const int16_t*>(w2_sf),
            reinterpret_cast<__gm__ uint8_t*>(inter_fp8),
            reinterpret_cast<__gm__ int16_t*>(inter_sf),
            reinterpret_cast<__gm__ uint64_t*>(meta_buf),
            reinterpret_cast<__gm__ bfloat16_t*>(output));
    } else {
        const uint32_t subblock = static_cast<uint32_t>(asc_get_sub_block_id());
        if (subblock == 0) {
            aiv0_pipeline<kHidden, kInter>(
                reinterpret_cast<__gm__ const int64_t*>(expert_tokens),
                num_experts,
                core_idx,
                reinterpret_cast<__gm__ const uint8_t*>(w13),
                reinterpret_cast<__gm__ const uint8_t*>(w2),
                reinterpret_cast<__gm__ uint64_t*>(meta_buf));
        } else {
            aiv1_pipeline<kHidden, kInter>(
                reinterpret_cast<__gm__ const int64_t*>(expert_tokens),
                num_experts,
                core_idx,
                reinterpret_cast<__gm__ uint8_t*>(inter_fp8),
                reinterpret_cast<__gm__ int16_t*>(inter_sf),
                reinterpret_cast<__gm__ uint64_t*>(meta_buf),
                activation_clamp);
        }
    }
}

}  // namespace tp_megamoe
#endif

extern "C" __global__ __aicore__ void tp_moe_fused_mlp(
    GM_ADDR x,
    GM_ADDR x_sf,
    GM_ADDR expert_tokens,
    GM_ADDR w13,
    GM_ADDR w13_sf,
    GM_ADDR w2,
    GM_ADDR w2_sf,
    GM_ADDR inter_fp8,
    GM_ADDR inter_sf,
    GM_ADDR meta_buf,
    GM_ADDR output,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(TpMoeFusedMlpTilingData);
    (void)workspace;
    if (TILING_KEY_IS(0)) {
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
        auto* td = reinterpret_cast<__gm__ const TpMoeFusedMlpTilingData*>(tiling);
        tp_megamoe::launch_tp_moe_fused_mlp<5120, 288>(
            x, x_sf, expert_tokens, w13, w13_sf, w2, w2_sf,
            inter_fp8, inter_sf, meta_buf, output,
            td->num_experts, td->activation_clamp);
#endif
    }
}
