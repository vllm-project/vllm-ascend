/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_GATE_W4_TILING_H
#define MIXED_W2_W4_GROUPED_MATMUL_SWIGLU_QUANT_DOWN_WEIGHT_NZ_GATE_W4_TILING_H

#include <cstdint>

// Host统一计算后传给AIC/AIV，避免两侧tiling不一致。
struct MixedW2W4TilingData {
    uint64_t narrow_nbs;       // Small: ceil(N/32 cores)，再按N64对齐，保留Gate32/Up32配对。
    uint64_t wide_nbs;         // Wide: ceil(N/16 lanes)，再按N64对齐，保留Gate32/Up32配对。
    uint64_t small_m_limit;    // AlignUp(wide_m_start-1, 16)。
    uint64_t n_only_mode;      // 兼容字段；自动tiling固定为0。
    uint64_t small_aiv_kbs;
    uint64_t small_aic_kbs;
    uint64_t small_mad_k;
    uint64_t middle_aiv_kbs;   // ABI兼容命名；自动tiling中表示Wide AIV K。
    uint64_t middle_aic_kbs;   // ABI兼容命名；自动tiling中表示Wide AIC K。
    uint64_t middle_mad_k;     // ABI兼容命名；自动tiling中表示Wide MMAD K。
    uint64_t wide_m_start;     // 当前expert的M >= 此值时使用2x16分核。
    uint64_t wide_m_limit;     // 宽档核内M tile容量，按16对齐。
    uint64_t double_l0c_m;     // Small档每个L0C buffer的M容量。
    uint64_t post_ub_offset;   // 独立SwiGLUQuant UB区域的32B对齐起点。
    uint64_t post_ub_bytes;    // 从post_ub_offset到256KiB UB末端的容量。
};

constexpr uint64_t kMixedW2W4MaxTileM = 256;
constexpr uint64_t kMixedW2W4WideTileM = 240;
constexpr uint64_t kMixedW2W4NarrowNCoreCount = 32;
constexpr uint64_t kMixedW2W4WideNCoreCount = 16;
constexpr uint64_t kMixedW2W4L1SlotBytes = 256 * 1024;
constexpr uint64_t kMixedW2W4W2AivInputBufferCount = 4;
constexpr uint64_t kMixedW2W4W4AivInputBufferCount = 2;
constexpr uint64_t kMixedW2W4AivOutputBufferCount = 2;
// Preserve the supplied tiling choices; this unused UB tail is no longer a LUT.
constexpr uint64_t kMixedW2W4W4AivReservedBytes = 512;

// Bit dequant needs no LUT. Keep the serialized 640-byte component slot;
// the former 512-byte table tail is reserved, zero-filled and never loaded.
constexpr uint64_t kMixedW2W4W4TilingHeaderAlignedBytes = (sizeof(MixedW2W4TilingData) + 31) / 32 * 32;
constexpr uint64_t kMixedW2W4W4TilingReservedBytes = 512;
constexpr uint64_t kMixedW2W4W4TilingBufferBytes =
    kMixedW2W4W4TilingHeaderAlignedBytes + kMixedW2W4W4TilingReservedBytes;

enum MixedW2W4TileMode : uint64_t {
    MIXED_W2_W4_SMALL = 0,
    MIXED_W2_W4_MIDDLE = 1,
    MIXED_W2_W4_WIDE = 2,
};

struct MixedW2W4TileDesc {
    uint64_t offset;
    uint64_t rows;
    uint64_t mode;
};

struct MixedW2W4KTileDesc {
    uint64_t offset;
    uint64_t extent;
};

struct MixedW2W4NTileDesc {
    uint64_t offset;
    uint64_t extent;
};

#ifdef __aicore__
#define MIXED_W2_W4_INLINE __aicore__ inline
#else
#define MIXED_W2_W4_INLINE inline
#endif

MIXED_W2_W4_INLINE bool MixedW2W4IsWideGroup(uint64_t group_m, uint64_t n_only_mode, uint64_t wide_m_start)
{
    return n_only_mode == 0 && group_m >= wide_m_start;
}

MIXED_W2_W4_INLINE uint64_t MixedW2W4NTileCount(uint64_t total_n, uint64_t base_n)
{
    return (total_n + base_n - 1) / base_n;
}

MIXED_W2_W4_INLINE MixedW2W4NTileDesc MixedW2W4GetNTile(uint64_t total_n, uint64_t base_n, uint64_t tile_id)
{
    const uint64_t offset = tile_id * base_n;
    const uint64_t remaining = total_n - offset;
    return {offset, remaining < base_n ? remaining : base_n};
}

MIXED_W2_W4_INLINE uint64_t MixedW2W4KTileCount(uint64_t total_k, uint64_t base_k)
{
    return (total_k + base_k - 1) / base_k;
}

MIXED_W2_W4_INLINE MixedW2W4KTileDesc MixedW2W4GetKTile(uint64_t total_k, uint64_t base_k, uint64_t tile_id)
{
    const uint64_t offset = tile_id * base_k;
    const uint64_t remaining = total_k - offset;
    return {offset, remaining < base_k ? remaining : base_k};
}

// 将total切成接近一半的两块，其中第一块取离total/2最近的16倍数，距离相同时取较小值。
MIXED_W2_W4_INLINE uint64_t MixedW2W4SplitNearHalf16(uint64_t total)
{
    const uint64_t lower = total / 32 * 16;
    const uint64_t upper = lower + 16;
    const uint64_t lower_twice = lower * 2;
    const uint64_t upper_twice = upper * 2;
    const uint64_t lower_distance = total >= lower_twice ? total - lower_twice : lower_twice - total;
    const uint64_t upper_distance = total >= upper_twice ? total - upper_twice : upper_twice - total;
    return lower_distance <= upper_distance ? lower : upper;
}

MIXED_W2_W4_INLINE uint64_t MixedW2W4NarrowTileCount(uint64_t group_m)
{
    return group_m <= kMixedW2W4MaxTileM ? 1 : 2;
}

MIXED_W2_W4_INLINE MixedW2W4TileDesc MixedW2W4GetNarrowTile(uint64_t group_m, uint64_t tile_id,
                                                  uint64_t small_m_limit)
{
    if (group_m <= kMixedW2W4MaxTileM) {
        const uint64_t mode = group_m <= small_m_limit ? MIXED_W2_W4_SMALL : MIXED_W2_W4_MIDDLE;
        return {0, group_m, mode};
    }
    const uint64_t first_m = MixedW2W4SplitNearHalf16(group_m);
    const uint64_t offset = tile_id == 0 ? 0 : first_m;
    const uint64_t rows = tile_id == 0 ? first_m : group_m - first_m;
    const uint64_t mode = rows <= small_m_limit ? MIXED_W2_W4_SMALL : MIXED_W2_W4_MIDDLE;
    return {offset, rows, mode};
}

MIXED_W2_W4_INLINE uint64_t MixedW2W4NOnlyTileCount(uint64_t group_m)
{
    if (group_m == 0) return 0;
    if (group_m <= kMixedW2W4MaxTileM) return 1;
    const uint64_t quotient = group_m / kMixedW2W4MaxTileM;
    const uint64_t remainder = group_m % kMixedW2W4MaxTileM;
    return quotient - 1 + (remainder == 0 ? 1 : 2);
}

MIXED_W2_W4_INLINE MixedW2W4TileDesc MixedW2W4GetNOnlyTile(uint64_t group_m, uint64_t tile_id,
                                                 uint64_t small_m_limit)
{
    if (group_m <= kMixedW2W4MaxTileM) {
        const uint64_t mode = group_m <= small_m_limit ? MIXED_W2_W4_SMALL : MIXED_W2_W4_MIDDLE;
        return {0, group_m, mode};
    }

    const uint64_t quotient = group_m / kMixedW2W4MaxTileM;
    const uint64_t remainder = group_m % kMixedW2W4MaxTileM;
    const uint64_t full_tile_count = quotient - 1;
    if (tile_id < full_tile_count) {
        return {tile_id * kMixedW2W4MaxTileM, kMixedW2W4MaxTileM, MIXED_W2_W4_MIDDLE};
    }

    const uint64_t tail_offset = full_tile_count * kMixedW2W4MaxTileM;
    const uint64_t tail_m = group_m - tail_offset;
    if (remainder == 0) return {tail_offset, tail_m, MIXED_W2_W4_MIDDLE};

    const uint64_t first_m = MixedW2W4SplitNearHalf16(tail_m);
    const uint64_t offset = tile_id == full_tile_count ? tail_offset : tail_offset + first_m;
    const uint64_t rows = tile_id == full_tile_count ? first_m : tail_m - first_m;
    const uint64_t mode = rows <= small_m_limit ? MIXED_W2_W4_SMALL : MIXED_W2_W4_MIDDLE;
    return {offset, rows, mode};
}

MIXED_W2_W4_INLINE uint64_t MixedW2W4WideTileCount(uint64_t local_m,
                                            uint64_t tile_m_limit = kMixedW2W4WideTileM)
{
    if (local_m == 0) return 0;
    if (local_m <= tile_m_limit) return 1;
    if (local_m <= 2 * tile_m_limit) return 2;
    return local_m / tile_m_limit + 1;
}

MIXED_W2_W4_INLINE MixedW2W4TileDesc MixedW2W4GetWideTile(uint64_t local_m, uint64_t tile_id,
                                                uint64_t tile_m_limit = kMixedW2W4WideTileM)
{
    if (local_m <= tile_m_limit) {
        return {0, local_m, MIXED_W2_W4_WIDE};
    }
    if (local_m <= 2 * tile_m_limit) {
        const uint64_t first_m = MixedW2W4SplitNearHalf16(local_m);
        if (tile_id == 0) return {0, first_m, MIXED_W2_W4_WIDE};
        return {first_m, local_m - first_m, MIXED_W2_W4_WIDE};
    }

    const uint64_t full_tile_count = local_m / tile_m_limit - 1;
    if (tile_id < full_tile_count) {
        return {tile_id * tile_m_limit, tile_m_limit, MIXED_W2_W4_WIDE};
    }
    const uint64_t tail_offset = full_tile_count * tile_m_limit;
    const uint64_t tail_m = local_m - tail_offset;
    const uint64_t first_m = MixedW2W4SplitNearHalf16(tail_m);
    if (tile_id == full_tile_count) return {tail_offset, first_m, MIXED_W2_W4_WIDE};
    return {tail_offset + first_m, tail_m - first_m, MIXED_W2_W4_WIDE};
}

#undef MIXED_W2_W4_INLINE

#endif
