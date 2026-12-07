// SPDX-License-Identifier: Apache-2.0
#ifndef MLA_PROLOG_NORM_CONST_H
#define MLA_PROLOG_NORM_CONST_H

#include "kernel_operator.h"

namespace mla_prolog_norm_const {
using namespace AscendC;

constexpr uint32_t TILE_ROWS = 4;
constexpr uint32_t Q_WIDTH = 1536;
constexpr uint32_t KV_WIDTH = 512;
constexpr uint32_t ROPE_WIDTH = 64;
constexpr uint32_t ROPE_HALF_WIDTH = ROPE_WIDTH / 2;
constexpr uint32_t NORM_WIDTH = Q_WIDTH + KV_WIDTH;
constexpr uint32_t INPUT_WIDTH = NORM_WIDTH + ROPE_WIDTH;
constexpr uint32_t ROPE_BYTES = ROPE_WIDTH * sizeof(bfloat16_t);
constexpr uint32_t MERGED_KR_OFFSET_BYTES = KV_WIDTH * sizeof(int8_t);
constexpr uint32_t MERGED_SCALE_OFFSET_BYTES = MERGED_KR_OFFSET_BYTES + ROPE_BYTES;
constexpr uint32_t MERGED_KV_TILE_SIZE = 128;
constexpr uint32_t MERGED_CACHE_SCALE_SLOTS = KV_WIDTH / MERGED_KV_TILE_SIZE;
constexpr uint32_t MERGED_WIDTH = MERGED_SCALE_OFFSET_BYTES + MERGED_CACHE_SCALE_SLOTS * sizeof(float);
constexpr uint32_t MERGED_ROW_STRIDE_BYTES = 672; // 21 * 32B (32B-aligned >= MERGED_WIDTH=656B)
constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t FP32_PER_BLOCK = UB_BLOCK_BYTES / sizeof(float);
constexpr uint32_t FP32_PER_REPEAT = 64;
constexpr uint32_t FP16_PER_REPEAT = 128;
constexpr uint32_t BLOCKS_PER_REPEAT = FP32_PER_REPEAT / FP32_PER_BLOCK;
constexpr uint32_t Q_REPEATS = Q_WIDTH / FP32_PER_REPEAT;           // 24
constexpr uint32_t KV_REPEATS = KV_WIDTH / FP32_PER_REPEAT;         // 8
constexpr uint32_t Q_F16_REPEATS = Q_WIDTH / FP16_PER_REPEAT;       // 12
constexpr uint32_t KV_F16_REPEATS = KV_WIDTH / FP16_PER_REPEAT;     // 4
constexpr uint32_t MERGED_KV_HALF_GROUP = MERGED_KV_TILE_SIZE / 2;  // 64
constexpr uint32_t MERGED_KV_GROUP_STRIDE = MERGED_KV_TILE_SIZE / FP32_PER_BLOCK; // 16
constexpr float INT8_QUANT_MAX = 127.0f;
constexpr uint32_t KV_CACHE_BF16 = 0;
constexpr uint32_t KV_CACHE_GROUPED_INT8 = 3;
constexpr uint32_t CACHE_SLOT_FROM_ROW = 0;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;

// queryOutQueue layout when quantFlag == true:
//   [0 .. TILE_ROWS * Q_WIDTH)           : int8 quantized Q (6144 B)
//   [TILE_ROWS * Q_WIDTH .. +256 B)      : float quantScale (64 floats, first nRows valid)
constexpr uint32_t QUERY_QUANT_SCALE_OFFSET_BYTES = TILE_ROWS * Q_WIDTH * sizeof(int8_t);
constexpr uint32_t QUERY_QUANT_OUT_BYTES = QUERY_QUANT_SCALE_OFFSET_BYTES + FP32_PER_REPEAT * sizeof(float);
constexpr uint32_t QUERY_BF16_OUT_BYTES = TILE_ROWS * Q_WIDTH * sizeof(bfloat16_t);
constexpr uint32_t CACHE_MERGED_OUT_BYTES = TILE_ROWS * MERGED_ROW_STRIDE_BYTES;
constexpr uint32_t CACHE_BF16_OUT_BYTES = TILE_ROWS * KV_WIDTH * sizeof(bfloat16_t);

// RepeatParams helpers (inlined & constant-folded by bisheng, no global ctors)
__aicore__ inline UnaryRepeatParams UnaryContig() { return {1, 1, 8, 8}; }
__aicore__ inline UnaryRepeatParams CastBf16ToF32() { return {1, 1, 8, 4}; }
__aicore__ inline UnaryRepeatParams CastF32ToBf16() { return {1, 1, 4, 8}; }
__aicore__ inline UnaryRepeatParams CastI32ToF16() { return {1, 1, 4, 8}; }
__aicore__ inline UnaryRepeatParams CastF16ToI8() { return {1, 1, 4, 8}; }
__aicore__ inline UnaryRepeatParams UnaryRstd2Blk() { return {1, 1, 1, 1}; }
__aicore__ inline BinaryRepeatParams BinaryContig() { return {1, 1, 1, 8, 8, 8}; }
__aicore__ inline BinaryRepeatParams BinaryRstd2Blk() { return {1, 1, 1, 1, 1, 1}; }
__aicore__ inline BinaryRepeatParams BinaryBcastRow() { return {1, 1, 0, 8, 8, 0}; }
__aicore__ inline BinaryRepeatParams BinaryKvPairMax()
{
    return {1, 1, 1, MERGED_KV_GROUP_STRIDE, MERGED_KV_GROUP_STRIDE, MERGED_KV_GROUP_STRIDE};
}
__aicore__ inline BinaryRepeatParams BinaryKvBcastGroup()
{
    return {1, 1, 0, MERGED_KV_GROUP_STRIDE, MERGED_KV_GROUP_STRIDE, 1};
}
__aicore__ inline BinaryRepeatParams BinaryRopeToFull() { return {1, 1, 1, 8, 4, 8}; }
__aicore__ inline BinaryRepeatParams BinaryRopeToHalf() { return {1, 1, 1, 4, 4, 8}; }
__aicore__ inline BinaryRepeatParams BinaryRopeCombine() { return {1, 1, 1, 8, 8, 4}; }
__aicore__ inline BrcbRepeatParams BrcbContig() { return {1, 8}; }

// Byte offsets inside smallBuf (all 256B-aligned)
constexpr uint32_t SB_RED_Q = 0;                      // 512 B (128 floats; 4*24=96 used)
constexpr uint32_t SB_RED_KV = 512;                   // 256 B (64 floats; 4*8=32 used)
constexpr uint32_t SB_RSTD = 768;                     // 256 B ([0..7]=Q, [8..15]=KV)
constexpr uint32_t SB_BRCB_RSTD = 1024;               // 512 B (16 blocks: [0..63]=Q, [64..127]=KV)
constexpr uint32_t SB_Q_MAX = 1536;                   // 256 B
constexpr uint32_t SB_Q_SAFE_MAX = 1792;              // 256 B
constexpr uint32_t SB_Q_INV = 2048;                   // 256 B
constexpr uint32_t SB_BRCB_Q_INV = 2304;              // 256 B
constexpr uint32_t SB_KV_MAX = 2560;                  // 256 B
constexpr uint32_t SB_KV_CLIP_MAX = 2816;             // 256 B
constexpr uint32_t SB_KV_NEG_CLIP_MAX = 3072;         // 256 B
constexpr uint32_t SB_KV_SCALE = 3328;                // 256 B
constexpr uint32_t SB_KV_SAFE_SCALE = 3584;           // 256 B
constexpr uint32_t SB_KV_INV_SCALE = 3840;            // 256 B
constexpr uint32_t SB_BRCB_KV_INV = 4096;             // 512 B (16 blocks)
constexpr uint32_t SB_BRCB_KV_POS_CLIP = 4608;        // 512 B (16 blocks)
constexpr uint32_t SB_BRCB_KV_NEG_CLIP = 5120;        // 512 B (16 blocks)
constexpr uint32_t SB_ALIGNED_SCALES = 5632;          // 256 B (4 * 8 floats)
constexpr uint32_t SB_ONES = 5888;                    // 256 B (64 * 1.0f)
constexpr uint32_t SB_CONST127 = 6144;                // 256 B (64 * 127.0f)
constexpr uint32_t SB_CMP_MASK = 6400;                // 256 B (uint8_t)
constexpr uint32_t SB_GATHER_OFF = 6656;              // 256 B (64 * uint32_t)
constexpr uint32_t SMALL_BUF_BYTES = 6912;

} // namespace mla_prolog_norm_const

#endif // MLA_PROLOG_NORM_CONST_H
