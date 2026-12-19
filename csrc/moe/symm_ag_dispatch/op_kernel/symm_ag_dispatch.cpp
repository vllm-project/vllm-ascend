/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include "kernel_operator.h"
#include "symm_ag_dispatch_tiling.h"

#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)
#include <cstdint>
#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
// Standalone Ascend 950DT (dav-3510) AIV kernel for fused P3-2 + Unpack/Sort/Gather:
// Fused MXFP8+TopK UBMEM P2P AllGather + SIMD Vectorized Stable Rank + 1-Read-K-Write Gather.
//
// Eliminates the intermediate packed_global HBM tensor and the separate Triton
// _unpack_gather_sort_mxfp8_kernel launch. Produces 100% bit-identical outputs:
//   - sorted_x         : [N, H]       uint8 (float8_e4m3fn)
//   - dyn_scale        : [N, H/32]    uint8 (float8_e8m0fnu)
//   - expanded_row_idx : [N]          int32 (orig_idx -> sorted_pos)
//   - expert_tokens    : [E]          int64 (per-expert token counts, group_list_type=1)
//   - topk_weights_bf16: [M_glob, K]  uint16 (bfloat16 RNE from float32)


namespace p3_ag_disp {

static constexpr uint32_t kNumMaxRanks = 8;
static constexpr uint32_t kMaxTopK = 16;
static constexpr uint32_t kMaxExperts = 512;
static constexpr uint32_t kMaxPairs = 3072;
static constexpr uint32_t kMaxDataBytes = 16384;
static constexpr uint32_t kL2SectorBytes = 128;
static constexpr int32_t kSentinelExpert = 0x7FFFFFFF;

static constexpr uint64_t kEpochOffset = 0;            // [0, 128)
static constexpr uint64_t kFlagsOffset = 128;          // [128, 1152)
static constexpr uint64_t kLocalMetaCacheOffset = 2048; // [2048, 34816): 32KB L2-hot local meta staging
static constexpr uint64_t kDataOffset = 34816;         // 2KB aligned (2048 + 32768)

// UB layout (256B-aligned sections, total ~84 KB << 248 KB)
static constexpr uint32_t kUbDataOff     = 0;       // 16 KB: 1 token (x_fp8 + x_sf)
static constexpr uint32_t kUbMetaOff     = 16384;   // 32 KB: all ranks' meta (ids + wts)
static constexpr uint32_t kUbCntOff      = 49152;   // 2 KB : int32_t cnt[512]
static constexpr uint32_t kUbOffOff      = 51200;   // 2 KB : int32_t off[512]
static constexpr uint32_t kUbPosOff      = 53248;   // 12 KB: int32_t pos[3072]
static constexpr uint32_t kUbExpCntOff   = 65536;   // 4 KB : int64_t exp_cnt[512]
static constexpr uint32_t kUbWtsBf16Off  = 69632;   // 8 KB : uint16_t wts_bf16[3072]
static constexpr uint32_t kUbTokPosOff   = 77824;   // 256 B: per-token K sorted positions
static constexpr uint32_t kUbTmpI64Off   = 78080;   // 8 KB : temp int64 ids DMA buffer (Phase 1)

static constexpr uint64_t kTimeoutCycles = 60ull * 1000000000ull;

struct alignas(8) SymmAgDispatchArgs {
    uint64_t x_fp8;                       // __gm__ const uint8_t* [M_loc, H]
    uint64_t x_sf;                        // __gm__ const uint8_t* [M_loc, H/32]
    uint64_t topk_ids;                    // __gm__ const int64_t* or int32_t* [M_loc, K]
    uint64_t topk_weights;                // __gm__ const uint32_t* (float32 bits) [M_loc, K]
    uint64_t sorted_x;                    // __gm__ uint8_t* [N, H]
    uint64_t dyn_scale;                   // __gm__ uint8_t* [N, H/32]
    uint64_t expanded_row_idx;            // __gm__ int32_t* [N]
    uint64_t expert_tokens;               // __gm__ int64_t* [E]
    uint64_t topk_weights_bf16;           // __gm__ uint16_t* [M_glob, K]
    uint64_t peer_ptrs[kNumMaxRanks];     // UBMEM base VAs per rank
    uint32_t rank_idx;                    // [0, num_ranks)
    uint32_t num_ranks;                   // [1, 8]
    uint32_t m_pad;                       // padded tokens per rank
    uint32_t m_loc;                       // actual local tokens (0 <= m_loc <= m_pad)
    uint32_t hidden;                      // H (multiple of 1024 so SF=H/32 is 32B aligned)
    uint32_t top_k;                       // K (1 <= K <= 16)
    uint32_t num_experts;                 // E (1 <= E <= 512)
    uint32_t max_m_pad;                   // capacity per rank in SymmBuffer
    uint32_t ids_is_int64;                // 1 if topk_ids is int64, 0 if int32
    uint32_t _pad;
};
static_assert(sizeof(SymmAgDispatchArgs) == 176, "SymmAgDispatchArgs ABI size mismatch");

__aicore__ __forceinline__ uint32_t align_up_u32(uint32_t x, uint32_t a) {
    return ((x + a - 1u) / a) * a;
}

__aicore__ __forceinline__ uint64_t align_up_u64(uint64_t x, uint64_t a) {
    return ((x + a - 1ull) / a) * a;
}

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64ull) {
    const uint64_t until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

__aicore__ __forceinline__ uint16_t f32_bits_to_bf16_rne(uint32_t bits) {
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

__simd_vf__ inline void vf_zero_row_i32(__ubuf__ int32_t* dst, uint32_t row_i32) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t z;
    asc_duplicate_scalar(z, static_cast<int32_t>(0));
    constexpr uint32_t kVecI32 = 64;
    uint32_t off = 0;
    for (; off + kVecI32 <= row_i32; off += kVecI32) {
        asc_storealign(dst + off, z, mask_b32);
    }
    if (off < row_i32) {
        const uint32_t rem = row_i32 - off;
        for (uint32_t i = 0; i < rem; ++i) {
            dst[off + i] = 0;
        }
    }
}

__simd_vf__ inline void vf_narrow_i64_to_i32(
    __ubuf__ int64_t* src,
    __ubuf__ int32_t* dst,
    uint32_t count
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    auto* src_i32 = reinterpret_cast<__ubuf__ int32_t*>(src);
    for (uint32_t off = 0; off < count; off += 64u) {
        vector_int32_t v0 = asc_loadalign(src_i32 + off * 2u);
        vector_int32_t v1 = asc_loadalign(src_i32 + off * 2u + 64u);
        vector_int32_t lo, hi;
        asc_deintlv(lo, hi, v0, v1);
        asc_storealign(dst + off, lo, mask_b32);
    }
}

__simd_vf__ inline void vf_finalize_local_meta(
    __ubuf__ int32_t* ub_ids,
    __ubuf__ float* ub_wts,
    uint32_t local_pairs,
    uint32_t pairs_per_rank,
    uint32_t meta_half_i32,
    int32_t num_experts
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t zeros_i32, sentinel_i32;
    vector_float zeros_f32;
    asc_duplicate_scalar(zeros_i32, static_cast<int32_t>(0));
    asc_duplicate_scalar(sentinel_i32, kSentinelExpert);
    asc_duplicate_scalar(zeros_f32, 0.0f);

    for (uint32_t off = 0; off < meta_half_i32; off += 64u) {
        vector_int32_t v_idx = asc_arange(static_cast<int32_t>(off));
        vector_int32_t v_ids = asc_loadalign(ub_ids + off);
        vector_float v_wts = asc_loadalign(ub_wts + off);

        vector_bool m_local = asc_lt_scalar(v_idx, static_cast<int32_t>(local_pairs), mask_b32);
        vector_bool m_ge0 = asc_ge_scalar(v_ids, static_cast<int32_t>(0), mask_b32);
        vector_bool m_ltE = asc_lt_scalar(v_ids, num_experts, mask_b32);
        vector_bool m_keep = asc_and(m_local, asc_and(m_ge0, m_ltE, mask_b32), mask_b32);
        v_ids = asc_select(v_ids, zeros_i32, m_keep);

        vector_bool m_tail = asc_ge_scalar(v_idx, static_cast<int32_t>(pairs_per_rank), mask_b32);
        v_ids = asc_select(sentinel_i32, v_ids, m_tail);

        v_wts = asc_select(v_wts, zeros_f32, m_local);

        asc_storealign(ub_ids + off, v_ids, mask_b32);
        asc_storealign(ub_wts + off, v_wts, mask_b32);
    }
}

// Fast SIMD path (pairs_per_rank <= 64, meta_half_bytes == 256, rank_meta_bytes == 512):
// Rank r's ids live at ub_meta_i32 + r * 128 (256B-aligned, 64 int32s with kSentinelExpert tail).
// Rank r's wts live at ub_meta_f32 + r * 128 + 64 (256B-aligned, 64 floats).

__simd_vf__ inline void vf_convert_wts_f32_to_bf16_per_rank(
    __ubuf__ float* ub_meta_f32,
    __ubuf__ bfloat16_t* ub_wts_bf16,
    uint32_t num_ranks
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    for (uint32_t r = 0; r < num_ranks; ++r) {
        vector_float v_f32 = asc_loadalign(ub_meta_f32 + r * 128u + 64u);
        vector_bfloat16_t v_bf16;
        asc_float2bfloat16_rn(v_bf16, v_f32, mask_b32, ASC_POSITION_EVEN);
        asc_storealign_pack(
            reinterpret_cast<__ubuf__ float*>(ub_wts_bf16 + r * 64u),
            reinterpret_cast<vector_float&>(v_bf16),
            mask_b32);
    }
}

__simd_vf__ inline void vf_pack_4ranks_ids_to_u8(
    __ubuf__ int32_t* ub_meta_i32,
    __ubuf__ uint8_t* ub_lo_u8,
    __ubuf__ uint8_t* ub_tag_u8,
    uint32_t r0,
    uint32_t num_ranks
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t zeros, ones, twos, sentinel;
    asc_duplicate_scalar(zeros, static_cast<int32_t>(0));
    asc_duplicate_scalar(ones, static_cast<int32_t>(1));
    asc_duplicate_scalar(twos, static_cast<int32_t>(2));
    asc_duplicate_scalar(sentinel, kSentinelExpert);

    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t r = r0 + j;
        vector_int32_t vid = (r < num_ranks) ? asc_loadalign(ub_meta_i32 + r * 128u) : sentinel;
        vector_bool m_b0 = asc_lt_scalar(vid, static_cast<int32_t>(256), mask_b32);
        vector_bool m_b1 = asc_and(
            asc_ge_scalar(vid, static_cast<int32_t>(256), mask_b32),
            asc_lt_scalar(vid, static_cast<int32_t>(512), mask_b32),
            mask_b32);
        vector_int32_t vtag = asc_select(zeros, twos, m_b0);
        vtag = asc_select(ones, vtag, m_b1);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ int32_t*>(ub_lo_u8 + j * 64u), vid, mask_b32);
        asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ int32_t*>(ub_tag_u8 + j * 64u), vtag, mask_b32);
    }
}

__simd_vf__ inline void vf_hist_init_zero(__ubuf__ uint16_t* ub_hist_u16) {
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t z;
    asc_duplicate_scalar(z, static_cast<uint16_t>(0));
    for (uint32_t b = 0; b < 4u; ++b) {
        asc_storealign(ub_hist_u16 + b * 128u, z, mask_b16);
    }
}

__simd_vf__ inline void vf_hist_accum_256(
    __ubuf__ uint8_t* ub_lo_u8,
    __ubuf__ uint8_t* ub_tag_u8,
    __ubuf__ uint16_t* ub_hist_u16
) {
    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    vector_uint8_t v_lo = asc_loadalign(ub_lo_u8);
    vector_uint8_t v_tag = asc_loadalign(ub_tag_u8);
    vector_bool m_b0 = asc_eq_scalar(v_tag, static_cast<uint8_t>(0), mask_b8);
    vector_bool m_b1 = asc_eq_scalar(v_tag, static_cast<uint8_t>(1), mask_b8);

    vector_uint16_t h0 = asc_loadalign(ub_hist_u16 + 0u * 128u);
    vector_uint16_t h1 = asc_loadalign(ub_hist_u16 + 1u * 128u);
    vector_uint16_t h2 = asc_loadalign(ub_hist_u16 + 2u * 128u);
    vector_uint16_t h3 = asc_loadalign(ub_hist_u16 + 3u * 128u);

    asc_frequency_histogram_bin0(h0, v_lo, m_b0);
    asc_frequency_histogram_bin1(h1, v_lo, m_b0);
    asc_frequency_histogram_bin0(h2, v_lo, m_b1);
    asc_frequency_histogram_bin1(h3, v_lo, m_b1);

    asc_storealign(ub_hist_u16 + 0u * 128u, h0, mask_b16);
    asc_storealign(ub_hist_u16 + 1u * 128u, h1, mask_b16);
    asc_storealign(ub_hist_u16 + 2u * 128u, h2, mask_b16);
    asc_storealign(ub_hist_u16 + 3u * 128u, h3, mask_b16);
}

__simd_vf__ inline void vf_widen_hist_u16_to_u32(
    __ubuf__ uint16_t* ub_hist_u16,
    __ubuf__ uint16_t* ub_tmp_u16,
    uint32_t num_experts
) {
    vector_uint16_t zero_u16;
    asc_duplicate_scalar(zero_u16, static_cast<uint16_t>(0));

    const uint32_t blocks = (num_experts + 127u) / 128u;
    for (uint32_t b = 0; b < blocks; ++b) {
        vector_uint16_t h = asc_loadalign(ub_hist_u16 + b * 128u);
        asc_storealign_intlv(ub_tmp_u16 + b * 256u, h, zero_u16);
    }
}

__simd_vf__ inline void vf_widen_hist_u32_to_i64(
    __ubuf__ uint32_t* ub_tmp_u32,
    __ubuf__ int64_t* ub_exp_cnt_i64,
    uint32_t num_experts
) {
    vector_uint32_t zero_u32;
    asc_duplicate_scalar(zero_u32, static_cast<uint32_t>(0));

    const uint32_t blocks64 = (num_experts + 63u) / 64u;
    for (uint32_t b = 0; b < blocks64; ++b) {
        vector_uint32_t v = asc_loadalign(ub_tmp_u32 + b * 64u);
        asc_storealign_intlv(
            reinterpret_cast<__ubuf__ uint32_t*>(ub_exp_cnt_i64 + b * 64u),
            v,
            zero_u32);
    }
}

__simd_vf__ inline void vf_compute_pos_range(
    __ubuf__ int32_t* ub_meta_i32,
    __ubuf__ int32_t* ub_out,
    uint32_t num_ranks,
    uint32_t pairs_per_rank,
    uint32_t idx_start,
    uint32_t idx_cnt
) {
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_int32_t zeros, ones;
    asc_duplicate_scalar(zeros, static_cast<int32_t>(0));
    asc_duplicate_scalar(ones, static_cast<int32_t>(1));
    vector_int32_t v_arange0 = asc_arange(static_cast<int32_t>(0));

    uint32_t r_cur = idx_start / pairs_per_rank;
    uint32_t p_cur = idx_start % pairs_per_rank;

    for (uint32_t k = 0; k < idx_cnt; ++k) {
        const int32_t e_i = ub_meta_i32[r_cur * 128u + p_cur];
        vector_int32_t v_acc = zeros;
        vector_bool m_p = asc_lt_scalar(v_arange0, static_cast<int32_t>(p_cur), mask_b32);

        for (uint32_t r = 0; r < num_ranks; ++r) {
            vector_int32_t vr = asc_loadalign(ub_meta_i32 + r * 128u);
            vector_bool m;
            if (r < r_cur) {
                m = asc_le_scalar(vr, e_i, mask_b32);
            } else if (r > r_cur) {
                m = asc_lt_scalar(vr, e_i, mask_b32);
            } else {
                vector_bool m_lt = asc_lt_scalar(vr, e_i, mask_b32);
                vector_bool m_eq = asc_eq_scalar(vr, e_i, m_p);
                m = asc_or(m_lt, m_eq, mask_b32);
            }
            v_acc = asc_add(v_acc, asc_select(ones, zeros, m), mask_b32);
        }

        vector_int32_t v_sum;
        asc_reduce_sum(v_sum, v_acc, mask_b32);
        asc_storealign_1st(ub_out + k, v_sum);

        ++p_cur;
        if (p_cur == pairs_per_rank) {
            p_cur = 0;
            ++r_cur;
        }
    }
}

} // namespace p3_ag_disp

#endif

extern "C" __global__ __aicore__ void symm_ag_dispatch(
    GM_ADDR x_fp8,
    GM_ADDR x_sf,
    GM_ADDR topk_ids,
    GM_ADDR topk_weights,
    GM_ADDR sorted_x,
    GM_ADDR dyn_scale,
    GM_ADDR expanded_row_idx,
    GM_ADDR expert_tokens,
    GM_ADDR topk_weights_bf16,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SymmAgDispatchTilingData);
    (void)workspace;
#if (defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510)

    p3_ag_disp::SymmAgDispatchArgs args{};
    auto* td = reinterpret_cast<__gm__ const SymmAgDispatchTilingData*>(tiling);
    args.x_fp8 = reinterpret_cast<uint64_t>(x_fp8);
    args.x_sf = reinterpret_cast<uint64_t>(x_sf);
    args.topk_ids = reinterpret_cast<uint64_t>(topk_ids);
    args.topk_weights = reinterpret_cast<uint64_t>(topk_weights);
    args.sorted_x = reinterpret_cast<uint64_t>(sorted_x);
    args.dyn_scale = reinterpret_cast<uint64_t>(dyn_scale);
    args.expanded_row_idx = reinterpret_cast<uint64_t>(expanded_row_idx);
    args.expert_tokens = reinterpret_cast<uint64_t>(expert_tokens);
    args.topk_weights_bf16 = reinterpret_cast<uint64_t>(topk_weights_bf16);
    args.rank_idx = td->rank_idx;
    args.num_ranks = td->num_ranks;
    args.m_pad = td->m_pad;
    args.m_loc = td->m_loc;
    args.hidden = td->hidden;
    args.top_k = td->top_k;
    args.num_experts = td->num_experts;
    args.max_m_pad = td->max_m_pad;
    args.ids_is_int64 = td->ids_is_int64;
    args._pad = 0u;
    for (uint32_t r = 0; r < args.num_ranks; ++r) {
        args.peer_ptrs[r] = td->peer_ptrs[r];
    }



    using namespace p3_ag_disp;

    const uint32_t bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t nblocks = static_cast<uint32_t>(AscendC::GetBlockNum());
    const uint32_t rank_idx = args.rank_idx;
    const uint32_t num_ranks = args.num_ranks;
    const uint32_t m_pad = args.m_pad;
    const uint32_t m_loc = args.m_loc;
    const uint32_t hidden = args.hidden;
    const uint32_t sf_bytes = hidden / 32u;
    const uint32_t data_row_bytes = hidden + sf_bytes;
    const uint32_t data_row_stride = align_up_u32(data_row_bytes, kL2SectorBytes);
    const uint32_t top_k = args.top_k;
    const uint32_t num_experts = args.num_experts;
    const uint32_t max_m_pad = args.max_m_pad;

    const uint32_t pairs_per_rank = m_pad * top_k;
    const uint32_t local_pairs = m_loc * top_k;
    const uint32_t total_tokens = num_ranks * m_pad;
    const uint32_t total_pairs = total_tokens * top_k;

    const uint32_t meta_half_bytes = align_up_u32(pairs_per_rank * 4u, 256u);
    const uint32_t meta_half_i32 = meta_half_bytes / 4u;
    const uint32_t rank_meta_bytes = meta_half_bytes * 2u;
    const uint32_t max_meta_half_bytes = align_up_u32(max_m_pad * top_k * 4u, 256u);
    const uint64_t rank_meta_stride = align_up_u64(static_cast<uint64_t>(max_meta_half_bytes) * 2ull, kL2SectorBytes);
    const uint64_t meta_slot_bytes = static_cast<uint64_t>(num_ranks) * rank_meta_stride;

    const uint64_t rank_data_stride = align_up_u64(static_cast<uint64_t>(max_m_pad) * data_row_stride, kL2SectorBytes);
    const uint64_t data_slot_bytes = static_cast<uint64_t>(num_ranks) * rank_data_stride;
    const uint64_t slot_bytes = meta_slot_bytes + data_slot_bytes;

    const uint64_t local_base = args.peer_ptrs[rank_idx];
    auto* local_epoch_ptr = reinterpret_cast<__gm__ uint64_t*>(local_base + kEpochOffset);
    const uint64_t epoch = asc_load_dev(local_epoch_ptr) + 1ull;
    const uint32_t slot = static_cast<uint32_t>(epoch & 1ull);
    const uint64_t slot_meta_base = kDataOffset + static_cast<uint64_t>(slot) * slot_bytes;
    const uint64_t slot_data_base = slot_meta_base + meta_slot_bytes;

    auto* ub_data_u8 = reinterpret_cast<__ubuf__ uint8_t*>(kUbDataOff);
    auto* ub_data_i32 = reinterpret_cast<__ubuf__ int32_t*>(kUbDataOff);
    auto* ub_meta_u8 = reinterpret_cast<__ubuf__ uint8_t*>(kUbMetaOff);
    auto* ub_meta_i32 = reinterpret_cast<__ubuf__ int32_t*>(kUbMetaOff);
    auto* ub_meta_f32 = reinterpret_cast<__ubuf__ float*>(kUbMetaOff);
    auto* ub_cnt = reinterpret_cast<__ubuf__ int32_t*>(kUbCntOff);
    auto* ub_off = reinterpret_cast<__ubuf__ int32_t*>(kUbOffOff);
    auto* ub_pos = reinterpret_cast<__ubuf__ int32_t*>(kUbPosOff);
    auto* ub_exp_cnt_i64 = reinterpret_cast<__ubuf__ int64_t*>(kUbExpCntOff);
    auto* ub_wts_bf16_u16 = reinterpret_cast<__ubuf__ uint16_t*>(kUbWtsBf16Off);
    auto* ub_wts_bf16 = reinterpret_cast<__ubuf__ bfloat16_t*>(kUbWtsBf16Off);
    auto* ub_tok_pos = reinterpret_cast<__ubuf__ int32_t*>(kUbTokPosOff);
    auto* ub_tmp_i64 = reinterpret_cast<__ubuf__ int64_t*>(kUbTmpI64Off);

    auto* x_fp8_gm = reinterpret_cast<__gm__ uint8_t*>(args.x_fp8);
    auto* x_sf_gm = reinterpret_cast<__gm__ uint8_t*>(args.x_sf);
    auto* ids_u8_gm = reinterpret_cast<__gm__ uint8_t*>(args.topk_ids);
    auto* wts_u8_gm = reinterpret_cast<__gm__ uint8_t*>(args.topk_weights);

    auto* sorted_x_gm = reinterpret_cast<__gm__ uint8_t*>(args.sorted_x);
    auto* dyn_scale_gm = reinterpret_cast<__gm__ uint8_t*>(args.dyn_scale);
    auto* exp_idx_gm = reinterpret_cast<__gm__ int32_t*>(args.expanded_row_idx);
    auto* exp_cnt_gm = reinterpret_cast<__gm__ int64_t*>(args.expert_tokens);
    auto* wts_bf16_gm = reinterpret_cast<__gm__ uint16_t*>(args.topk_weights_bf16);

    // =========================================================================
    // Phase 1: Parallel Broadcast Push of local (x_fp8, x_sf) + SIMD-packed meta
    // =========================================================================
    const uint32_t total_p1_tasks = total_tokens + num_ranks;
    bool p1_ran = false;
    for (uint32_t task = bid; task < total_p1_tasks; task += nblocks) {
        if (p1_ran) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }

        if (task < total_tokens) {
            const uint32_t dst_step = task / m_pad;
            const uint32_t dst_rank = (rank_idx + dst_step) % num_ranks;
            const uint32_t local_m = task % m_pad;

            if (local_m < m_loc) {
                asc_copy_gm2ub_align(
                    ub_data_u8,
                    x_fp8_gm + static_cast<uint64_t>(local_m) * hidden,
                    /*burst_num=*/1,
                    /*burst_len=*/hidden,
                    /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    /*src_stride_bytes=*/hidden,
                    /*dst_stride_bytes=*/hidden);
                asc_copy_gm2ub_align(
                    ub_data_u8 + hidden,
                    x_sf_gm + static_cast<uint64_t>(local_m) * sf_bytes,
                    /*burst_num=*/1,
                    /*burst_len=*/sf_bytes,
                    /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    /*src_stride_bytes=*/sf_bytes,
                    /*dst_stride_bytes=*/sf_bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            } else {
                vf_zero_row_i32(ub_data_i32, data_row_bytes / 4u);
                asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
                asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            }

            const uint64_t dst_addr = args.peer_ptrs[dst_rank] + slot_data_base +
                static_cast<uint64_t>(rank_idx) * rank_data_stride +
                static_cast<uint64_t>(local_m) * data_row_stride;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(dst_addr),
                ub_data_u8,
                /*burst_num=*/1,
                /*burst_len=*/data_row_bytes,
                asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                /*dst_stride_bytes=*/data_row_bytes,
                /*src_stride_bytes=*/data_row_bytes);
        } else {
            const uint32_t dst_step = task - total_tokens;
            const uint32_t dst_rank = (rank_idx + dst_step) % num_ranks;
            auto* ub_ids = reinterpret_cast<__ubuf__ int32_t*>(ub_meta_u8);
            auto* ub_wts = reinterpret_cast<__ubuf__ float*>(ub_meta_u8 + meta_half_bytes);

            if (local_pairs > 0) {
                const uint32_t wts_in_bytes = local_pairs * 4u;
                asc_copy_gm2ub_align(
                    ub_meta_u8 + meta_half_bytes,
                    wts_u8_gm,
                    /*burst_num=*/1,
                    /*burst_len=*/wts_in_bytes,
                    /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
                    asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    /*src_stride_bytes=*/wts_in_bytes,
                    /*dst_stride_bytes=*/wts_in_bytes);

                if (args.ids_is_int64 != 0) {
                    const uint32_t ids_in_bytes = local_pairs * 8u;
                    asc_copy_gm2ub_align(
                        reinterpret_cast<__ubuf__ uint8_t*>(ub_tmp_i64),
                        ids_u8_gm,
                        /*burst_num=*/1,
                        /*burst_len=*/ids_in_bytes,
                        /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        /*src_stride_bytes=*/ids_in_bytes,
                        /*dst_stride_bytes=*/ids_in_bytes);
                } else {
                    const uint32_t ids_in_bytes = local_pairs * 4u;
                    asc_copy_gm2ub_align(
                        ub_meta_u8,
                        ids_u8_gm,
                        /*burst_num=*/1,
                        /*burst_len=*/ids_in_bytes,
                        /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                        /*src_stride_bytes=*/ids_in_bytes,
                        /*dst_stride_bytes=*/ids_in_bytes);
                }

                asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);

                if (args.ids_is_int64 != 0) {
                    vf_narrow_i64_to_i32(ub_tmp_i64, ub_ids, local_pairs);
                    asc_sync_pipe(PIPE_V);
                }
            }

            vf_finalize_local_meta(
                ub_ids, ub_wts, local_pairs, pairs_per_rank, meta_half_i32, static_cast<int32_t>(num_experts));
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

            const uint64_t dst_meta_addr = args.peer_ptrs[dst_rank] + slot_meta_base +
                static_cast<uint64_t>(rank_idx) * rank_meta_stride;
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(dst_meta_addr),
                ub_meta_u8,
                /*burst_num=*/1,
                /*burst_len=*/rank_meta_bytes,
                asc_store_l2_cache_mode::NOTALLOC_CLEAN,
                /*dst_stride_bytes=*/rank_meta_bytes,
                /*src_stride_bytes=*/rank_meta_bytes);
        }

        p1_ran = true;
    }

    // =========================================================================
    // Phase 2: Local Barrier -> Remote Epoch Publish -> Peer Arrival Poll -> Barrier
    // =========================================================================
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
            args.peer_ptrs[peer] + kFlagsOffset + static_cast<uint64_t>(rank_idx) * kL2SectorBytes);
        asc_store_dev(remote_flag_ptr, epoch);
        asc_sync_data_barrier(DSB_DDR);

        auto* local_flag_ptr = reinterpret_cast<__gm__ uint64_t*>(
            local_base + kFlagsOffset + static_cast<uint64_t>(peer) * kL2SectorBytes);
        const uint64_t start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
        while (asc_load_dev(local_flag_ptr) < epoch) {
            if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kTimeoutCycles) {
                __asc_aicore::printf(
                    "symm_ag_dispatch peer timeout: rank=%u peer=%u expected_epoch=%llu got=%llu\n",
                    rank_idx, peer, epoch, asc_load_dev(local_flag_ptr));
                trap();
            }
            backoff();
        }

        // Pull this peer's meta once with NOTALLOC_DROP and stage it into the local-only
        // L2-cached meta cache so all Phase 3 cores hit L2 instead of serializing 64x on HBM.
        const uint64_t src_meta_addr = local_base + slot_meta_base +
            static_cast<uint64_t>(peer) * rank_meta_stride;
        const uint64_t dst_l2_meta_addr = local_base + kLocalMetaCacheOffset +
            static_cast<uint64_t>(peer) * rank_meta_bytes;
        asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
        asc_copy_gm2ub_align(
            ub_meta_u8,
            reinterpret_cast<__gm__ uint8_t*>(src_meta_addr),
            /*burst_num=*/1,
            /*burst_len=*/rank_meta_bytes,
            /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
            asc_load_l2_cache_mode::NOTALLOC_DROP,
            /*src_stride_bytes=*/rank_meta_bytes,
            /*dst_stride_bytes=*/rank_meta_bytes);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(dst_l2_meta_addr),
            ub_meta_u8,
            /*burst_num=*/1,
            /*burst_len=*/rank_meta_bytes,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            /*dst_stride_bytes=*/rank_meta_bytes,
            /*src_stride_bytes=*/rank_meta_bytes);
    }

    if (bid == 0) {
        asc_store_dev(local_epoch_ptr, epoch);
        asc_sync_data_barrier(DSB_DDR);
    }

    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_inter_arrive(PIPE_MTE3, 1);
    asc_sync_inter_wait(PIPE_S, 1);
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);

    // =========================================================================
    // Phase 3: Fused Unpack + Stable Sort + 1-Read-K-Write Gather
    // =========================================================================
    const uint32_t total_meta_bytes = num_ranks * rank_meta_bytes;
    if (pairs_per_rank <= 64u) {
        if (bid >= total_tokens && bid < nblocks - 2u) {
            return;
        }
        asc_copy_gm2ub_align(
            ub_meta_u8,
            reinterpret_cast<__gm__ uint8_t*>(local_base + kLocalMetaCacheOffset),
            /*burst_num=*/1,
            /*burst_len=*/total_meta_bytes,
            /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
            asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
            /*src_stride_bytes=*/total_meta_bytes,
            /*dst_stride_bytes=*/total_meta_bytes);

        // ---------------------------------------------------------------------
        // Fast 100%-SIMD Path (covers ALL decode shapes up to M_pad=10, K=6 & M_pad=21, K=3)
        // ---------------------------------------------------------------------
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

        // Role 1 (Core 63): SIMD f32 -> bf16 weights conversion & store
        if (bid == nblocks - 1u) {
            vf_convert_wts_f32_to_bf16_per_rank(ub_meta_f32, ub_wts_bf16, num_ranks);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            const uint32_t rank_wts_bytes = pairs_per_rank * sizeof(uint16_t);
            for (uint32_t r = 0; r < num_ranks; ++r) {
                asc_copy_ub2gm_align(
                    wts_bf16_gm + static_cast<uint64_t>(r) * pairs_per_rank,
                    ub_wts_bf16_u16 + static_cast<uint64_t>(r) * 64u,
                    /*burst_num=*/1,
                    /*burst_len=*/rank_wts_bytes,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    /*dst_stride_bytes=*/rank_wts_bytes,
                    /*src_stride_bytes=*/rank_wts_bytes);
            }
        }

        // Role 2 (Core 62): Hardware asc_frequency_histogram_bin0/bin1 for ALL E<=512 experts (~0.1 us!)
        if (bid == nblocks - 2u) {
            auto* ub_hist_u16 = reinterpret_cast<__ubuf__ uint16_t*>(kUbCntOff);          // 1024 B (512 u16)
            auto* ub_lo_u8 = reinterpret_cast<__ubuf__ uint8_t*>(kUbOffOff);              // 256 B
            auto* ub_tag_u8 = reinterpret_cast<__ubuf__ uint8_t*>(kUbOffOff + 256u);      // 256 B
            vf_hist_init_zero(ub_hist_u16);
            asc_sync_pipe(PIPE_V);
            for (uint32_t r0 = 0; r0 < num_ranks; r0 += 4u) {
                vf_pack_4ranks_ids_to_u8(ub_meta_i32, ub_lo_u8, ub_tag_u8, r0, num_ranks);
                asc_sync_pipe(PIPE_V);
                vf_hist_accum_256(ub_lo_u8, ub_tag_u8, ub_hist_u16);
                asc_sync_pipe(PIPE_V);
            }
            vf_widen_hist_u16_to_u32(ub_hist_u16, reinterpret_cast<__ubuf__ uint16_t*>(kUbOffOff), num_experts);
            asc_sync_pipe(PIPE_V);
            vf_widen_hist_u32_to_i64(reinterpret_cast<__ubuf__ uint32_t*>(kUbOffOff), ub_exp_cnt_i64, num_experts);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            const uint32_t cnt_bytes = num_experts * sizeof(int64_t);
            asc_copy_ub2gm_align(
                reinterpret_cast<__gm__ uint8_t*>(exp_cnt_gm),
                reinterpret_cast<__ubuf__ uint8_t*>(ub_exp_cnt_i64),
                /*burst_num=*/1,
                /*burst_len=*/cnt_bytes,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                /*dst_stride_bytes=*/cnt_bytes,
                /*src_stride_bytes=*/cnt_bytes);
        }

        // Role 3 (Cores 0..total_tokens-1): 1-Read-K-Write token gather + direct exp_idx store!
        // Zero duplicate pos computation: each token's K positions are computed on PIPE_V
        // overlapped with PIPE_MTE2 loading the 5.3KB token, then written directly to exp_idx_gm.
        bool p3_ran = false;
        for (uint32_t tok = bid; tok < total_tokens; tok += nblocks) {
            if (p3_ran) {
                asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                asc_sync_notify(PIPE_MTE3, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_MTE3, PIPE_V, EVENT_ID0);
                asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
                asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            }

            const uint32_t src_rank = tok / m_pad;
            const uint32_t local_m = tok % m_pad;
            const uint64_t src_addr = local_base + slot_data_base +
                static_cast<uint64_t>(src_rank) * rank_data_stride +
                static_cast<uint64_t>(local_m) * data_row_stride;

            asc_copy_gm2ub_align(
                ub_data_u8,
                reinterpret_cast<__gm__ uint8_t*>(src_addr),
                /*burst_num=*/1,
                /*burst_len=*/data_row_bytes,
                /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
                asc_load_l2_cache_mode::NOTALLOC_DROP,
                /*src_stride_bytes=*/data_row_bytes,
                /*dst_stride_bytes=*/data_row_bytes);

            vf_compute_pos_range(ub_meta_i32, ub_tok_pos, num_ranks, pairs_per_rank, tok * top_k, top_k);

            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);

            const uint32_t tok_idx_bytes = top_k * sizeof(int32_t);
            asc_copy_ub2gm_align(
                exp_idx_gm + static_cast<uint64_t>(tok) * top_k,
                ub_tok_pos,
                /*burst_num=*/1,
                /*burst_len=*/tok_idx_bytes,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                /*dst_stride_bytes=*/tok_idx_bytes,
                /*src_stride_bytes=*/tok_idx_bytes);

            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

            for (uint32_t kk = 0; kk < top_k; ++kk) {
                const uint64_t dst_row = static_cast<uint64_t>(ub_tok_pos[kk]);
                asc_copy_ub2gm_align(
                    sorted_x_gm + dst_row * hidden,
                    ub_data_u8,
                    /*burst_num=*/1,
                    /*burst_len=*/hidden,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    /*dst_stride_bytes=*/hidden,
                    /*src_stride_bytes=*/hidden);
                asc_copy_ub2gm_align(
                    dyn_scale_gm + dst_row * sf_bytes,
                    ub_data_u8 + hidden,
                    /*burst_num=*/1,
                    /*burst_len=*/sf_bytes,
                    asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                    /*dst_stride_bytes=*/sf_bytes,
                    /*src_stride_bytes=*/sf_bytes);
            }

            p3_ran = true;
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Fallback O(N + E) Counting Sort Path (large batch pairs_per_rank > 64, up to N=3072)
    // -------------------------------------------------------------------------
    if (bid >= total_tokens && bid < nblocks - 3u) {
        return;
    }
    asc_copy_gm2ub_align(
        ub_meta_u8,
        reinterpret_cast<__gm__ uint8_t*>(local_base + kLocalMetaCacheOffset),
        /*burst_num=*/1,
        /*burst_len=*/total_meta_bytes,
        /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
        /*src_stride_bytes=*/total_meta_bytes,
        /*dst_stride_bytes=*/total_meta_bytes);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);

    for (uint32_t e = 0; e < num_experts; ++e) {
        ub_cnt[e] = 0;
    }
    for (uint32_t r = 0; r < num_ranks; ++r) {
        auto* r_ids = reinterpret_cast<__ubuf__ int32_t*>(ub_meta_u8 + static_cast<uint64_t>(r) * rank_meta_bytes);
        for (uint32_t p = 0; p < pairs_per_rank; ++p) {
            uint32_t e = static_cast<uint32_t>(r_ids[p]);
            if (e >= num_experts) {
                e = 0;
            }
            ub_cnt[e] += 1;
        }
    }
    int32_t acc = 0;
    for (uint32_t e = 0; e < num_experts; ++e) {
        ub_off[e] = acc;
        acc += ub_cnt[e];
    }
    {
        uint32_t orig = 0;
        for (uint32_t r = 0; r < num_ranks; ++r) {
            auto* r_ids = reinterpret_cast<__ubuf__ int32_t*>(ub_meta_u8 + static_cast<uint64_t>(r) * rank_meta_bytes);
            for (uint32_t p = 0; p < pairs_per_rank; ++p, ++orig) {
                uint32_t e = static_cast<uint32_t>(r_ids[p]);
                if (e >= num_experts) {
                    e = 0;
                }
                ub_pos[orig] = ub_off[e]++;
            }
        }
    }

    const uint32_t core_cnt = nblocks - 1u;
    const uint32_t core_idx = nblocks - 2u;
    const uint32_t core_wts = nblocks - 3u;

    if (bid == core_cnt) {
        for (uint32_t e = 0; e < num_experts; ++e) {
            ub_exp_cnt_i64[e] = static_cast<int64_t>(ub_cnt[e]);
        }
        asc_sync_data_barrier(DSB_UB);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint32_t cnt_bytes = num_experts * sizeof(int64_t);
        asc_copy_ub2gm_align(
            reinterpret_cast<__gm__ uint8_t*>(exp_cnt_gm),
            reinterpret_cast<__ubuf__ uint8_t*>(ub_exp_cnt_i64),
            /*burst_num=*/1,
            /*burst_len=*/cnt_bytes,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            /*dst_stride_bytes=*/cnt_bytes,
            /*src_stride_bytes=*/cnt_bytes);
    }

    if (bid == core_idx) {
        asc_sync_data_barrier(DSB_UB);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint32_t pos_bytes = total_pairs * sizeof(int32_t);
        asc_copy_ub2gm_align(
            exp_idx_gm,
            ub_pos,
            /*burst_num=*/1,
            /*burst_len=*/pos_bytes,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            /*dst_stride_bytes=*/pos_bytes,
            /*src_stride_bytes=*/pos_bytes);
    }

    if (bid == core_wts) {
        uint32_t orig = 0;
        for (uint32_t r = 0; r < num_ranks; ++r) {
            auto* r_wts = reinterpret_cast<__ubuf__ uint32_t*>(
                ub_meta_u8 + static_cast<uint64_t>(r) * rank_meta_bytes + meta_half_bytes);
            for (uint32_t p = 0; p < pairs_per_rank; ++p, ++orig) {
                ub_wts_bf16_u16[orig] = f32_bits_to_bf16_rne(r_wts[p]);
            }
        }
        asc_sync_data_barrier(DSB_UB);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const uint32_t wts_bytes = total_pairs * sizeof(uint16_t);
        asc_copy_ub2gm_align(
            wts_bf16_gm,
            ub_wts_bf16_u16,
            /*burst_num=*/1,
            /*burst_len=*/wts_bytes,
            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
            /*dst_stride_bytes=*/wts_bytes,
            /*src_stride_bytes=*/wts_bytes);
    }

    bool p3_ran = false;
    for (uint32_t tok = bid; tok < total_tokens; tok += nblocks) {
        if (p3_ran) {
            asc_sync_notify(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        }

        const uint32_t src_rank = tok / m_pad;
        const uint32_t local_m = tok % m_pad;
        const uint64_t src_addr = local_base + slot_data_base +
            static_cast<uint64_t>(src_rank) * rank_data_stride +
            static_cast<uint64_t>(local_m) * data_row_stride;

        asc_copy_gm2ub_align(
            ub_data_u8,
            reinterpret_cast<__gm__ uint8_t*>(src_addr),
            /*burst_num=*/1,
            /*burst_len=*/data_row_bytes,
            /*left_pad=*/0, /*right_pad=*/0, /*enable_const_pad=*/false,
            asc_load_l2_cache_mode::NOTALLOC_DROP,
            /*src_stride_bytes=*/data_row_bytes,
            /*dst_stride_bytes=*/data_row_bytes);

        asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

        const uint32_t base_orig = tok * top_k;
        for (uint32_t kk = 0; kk < top_k; ++kk) {
            const uint64_t dst_row = static_cast<uint64_t>(ub_pos[base_orig + kk]);
            asc_copy_ub2gm_align(
                sorted_x_gm + dst_row * hidden,
                ub_data_u8,
                /*burst_num=*/1,
                /*burst_len=*/hidden,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                /*dst_stride_bytes=*/hidden,
                /*src_stride_bytes=*/hidden);
            asc_copy_ub2gm_align(
                dyn_scale_gm + dst_row * sf_bytes,
                ub_data_u8 + hidden,
                /*burst_num=*/1,
                /*burst_len=*/sf_bytes,
                asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                /*dst_stride_bytes=*/sf_bytes,
                /*src_stride_bytes=*/sf_bytes);
        }

        p3_ran = true;
    }

#endif
}
