// SPDX-License-Identifier: Apache-2.0
#ifndef MLA_PROLOG_NORM_SERIAL_CONST_H
#define MLA_PROLOG_NORM_SERIAL_CONST_H

#include <cstddef>
#include <cstdint>
#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#endif

namespace mla_prolog_norm_serial_const {
// Down-projection columns are [Q, KV, KR]. Host validation and device addressing
// must use the same layout, including the byte-packed merged INT8 cache row.
constexpr uint32_t Q_WIDTH = 1536;
constexpr uint32_t KV_WIDTH = 512;
constexpr uint32_t ROPE_WIDTH = 64;
constexpr uint32_t ROPE_HALF_WIDTH = ROPE_WIDTH / 2;
constexpr uint32_t NORM_WIDTH = Q_WIDTH + KV_WIDTH;
constexpr uint32_t INPUT_WIDTH = NORM_WIDTH + ROPE_WIDTH;
constexpr uint32_t MERGED_KV_TILE_SIZE = 128;
constexpr uint32_t MERGED_CACHE_SCALE_SLOTS = KV_WIDTH / MERGED_KV_TILE_SIZE;
constexpr uint32_t MERGED_KR_OFFSET_BYTES = KV_WIDTH * sizeof(uint8_t);
constexpr uint32_t MERGED_SCALE_OFFSET_BYTES = MERGED_KR_OFFSET_BYTES + ROPE_WIDTH * sizeof(uint16_t);
constexpr uint32_t MERGED_SCALE_BYTES = MERGED_CACHE_SCALE_SLOTS * sizeof(float);
constexpr uint32_t MERGED_WIDTH = MERGED_SCALE_OFFSET_BYTES + MERGED_SCALE_BYTES;

constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t FP32_PER_BLOCK = UB_BLOCK_BYTES / sizeof(float);
constexpr uint32_t BF16_PER_BLOCK = UB_BLOCK_BYTES / sizeof(uint16_t);
constexpr uint32_t FP32_PER_REPEAT = 64;
constexpr uint32_t FP16_PER_REPEAT = 128;
constexpr uint32_t BLOCKS_PER_REPEAT = FP32_PER_REPEAT / FP32_PER_BLOCK;
constexpr uint32_t CONTIGUOUS_REPEAT_STRIDE = 8;
constexpr uint32_t CAST_REPEAT_STRIDE = 4;
constexpr uint32_t MAX_VECTOR_REPEATS = 255;
constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t NORM_SECTION_COUNT = 2;
constexpr uint32_t GATHER_EVEN_ELEMENTS = 1;
constexpr uint32_t GATHER_ODD_ELEMENTS = 2;
constexpr uint64_t FULL_VECTOR_MASK = 0xFFFFFFFFFFFFFFFFULL;

constexpr int64_t WEIGHT_QUANT_NONE = 0;
constexpr int64_t WEIGHT_QUANT_INT8 = 2;
constexpr int64_t KV_CACHE_BF16 = 0;
constexpr int64_t KV_CACHE_GROUPED_INT8 = 3;
constexpr int64_t CACHE_MODE_PAGED = 0;
constexpr int64_t CACHE_MODE_BSND = 1;
constexpr int64_t CACHE_MODE_TND = 2;

constexpr size_t INPUT_X = 0;
constexpr size_t INPUT_GAMMA_Q = 1;
constexpr size_t INPUT_GAMMA_KV = 2;
constexpr size_t INPUT_SIN = 3;
constexpr size_t INPUT_COS = 4;
constexpr size_t INPUT_INDEX = 5;
constexpr size_t INPUT_CLIP = 6;
constexpr size_t INPUT_SMOOTH = 7;
constexpr size_t INPUT_KV_CACHE = 8;
constexpr size_t INPUT_KR_CACHE = 9;
constexpr size_t INPUT_DEQUANT_SCALE_W = 10;
constexpr size_t INPUT_DEQUANT_SCALE_X = 11;

constexpr size_t OUTPUT_NORMALIZED = 0;
constexpr size_t OUTPUT_QUANTIZED = 1;
constexpr size_t OUTPUT_QUANT_SCALE = 2;
constexpr size_t OUTPUT_KV_CACHE = 3;
constexpr size_t OUTPUT_KR_CACHE = 4;

constexpr size_t ATTR_WEIGHT_QUANT_MODE = 0;
constexpr size_t ATTR_KV_CACHE_QUANT_MODE = 1;
constexpr size_t ATTR_TILE_SIZE = 2;
constexpr size_t ATTR_EPS_Q = 3;
constexpr size_t ATTR_EPS_KV = 4;
constexpr size_t ATTR_CACHE_MODE = 5;
constexpr size_t ATTR_QC_QR_SCALE = 6;
constexpr size_t ATTR_KC_SCALE = 7;

constexpr int64_t MAX_ROWS = 65536;
constexpr int64_t BF16_SMALL_MAX_ROWS = 64;
constexpr uint64_t MIN_DEQUANT_UB_BYTES = 180224;
constexpr uint64_t MIN_NORM_UB_BYTES = 131072;
constexpr uint64_t BF16_RESERVED_UB_BYTES = 8192;
constexpr float DEFAULT_EPSILON = 1e-5f;

#ifdef __CCE_AICORE__
using namespace AscendC;

constexpr uint32_t TILE_ROWS = 4;
constexpr uint32_t ROPE_BYTES = ROPE_WIDTH * sizeof(bfloat16_t);
constexpr uint32_t Q_REPEATS = Q_WIDTH / FP32_PER_REPEAT;
constexpr uint32_t KV_REPEATS = KV_WIDTH / FP32_PER_REPEAT;
constexpr uint32_t Q_F16_REPEATS = Q_WIDTH / FP16_PER_REPEAT;
constexpr uint32_t KV_F16_REPEATS = KV_WIDTH / FP16_PER_REPEAT;
constexpr uint32_t MERGED_KV_HALF_GROUP = MERGED_KV_TILE_SIZE / 2;
constexpr uint32_t MERGED_KV_GROUP_STRIDE = MERGED_KV_TILE_SIZE / FP32_PER_BLOCK;
constexpr uint32_t Q_REDUCTION_REPEAT_STRIDE = Q_REPEATS / FP32_PER_BLOCK;
constexpr uint32_t KV_REDUCTION_REPEAT_STRIDE = KV_REPEATS / FP32_PER_BLOCK;
constexpr uint32_t ROPE_INPUT_TENSOR_COUNT = 2;
constexpr float INT8_QUANT_MAX = 127.0f;

// queryOutQueue layout when quantFlag == true:
//   [0 .. TILE_ROWS * Q_WIDTH)           : int8 quantized Q
//   [TILE_ROWS * Q_WIDTH .. +256 B)      : float quantScale (64 floats, first nRows valid)
constexpr uint32_t QUERY_QUANT_SCALE_OFFSET_BYTES = TILE_ROWS * Q_WIDTH * sizeof(int8_t);
constexpr uint32_t QUERY_QUANT_OUT_BYTES = QUERY_QUANT_SCALE_OFFSET_BYTES + FP32_PER_REPEAT * sizeof(float);
constexpr uint32_t QUERY_BF16_OUT_BYTES = TILE_ROWS * Q_WIDTH * sizeof(bfloat16_t);
// Merged cache queue layout: contiguous KV and KR sections, then one UB block per token's scales.
constexpr uint32_t MERGED_KR_UB_OFFSET_BYTES = TILE_ROWS * KV_WIDTH * sizeof(int8_t);
constexpr uint32_t MERGED_SCALE_UB_OFFSET_BYTES = MERGED_KR_UB_OFFSET_BYTES + TILE_ROWS * ROPE_BYTES;
constexpr uint32_t CACHE_MERGED_OUT_BYTES = MERGED_SCALE_UB_OFFSET_BYTES + TILE_ROWS * UB_BLOCK_BYTES;
constexpr uint32_t CACHE_BF16_OUT_BYTES = TILE_ROWS * KV_WIDTH * sizeof(bfloat16_t);

// Ascend C repeat parameters use 32-byte blocks for their stride fields.
__aicore__ inline UnaryRepeatParams UnaryContig()
{
    return {1, 1, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline UnaryRepeatParams CastBf16ToF32()
{
    return {1, 1, CONTIGUOUS_REPEAT_STRIDE, CAST_REPEAT_STRIDE};
}
__aicore__ inline UnaryRepeatParams CastF32ToBf16()
{
    return {1, 1, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline UnaryRepeatParams CastI32ToF16()
{
    return {1, 1, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline UnaryRepeatParams CastF16ToI8()
{
    return {1, 1, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline UnaryRepeatParams UnaryRstd2Blk() { return {1, 1, 1, 1}; }
__aicore__ inline BinaryRepeatParams BinaryContig()
{
    return {1, 1, 1, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline BinaryRepeatParams BinaryRstd2Blk() { return {1, 1, 1, 1, 1, 1}; }
__aicore__ inline BinaryRepeatParams BinaryBcastRow()
{
    return {1, 1, 0, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, 0};
}
__aicore__ inline BinaryRepeatParams BinaryKvPairMax()
{
    return {1, 1, 1, MERGED_KV_GROUP_STRIDE, MERGED_KV_GROUP_STRIDE, MERGED_KV_GROUP_STRIDE};
}
__aicore__ inline BinaryRepeatParams BinaryKvBcastGroup()
{
    return {1, 1, 0, MERGED_KV_GROUP_STRIDE, MERGED_KV_GROUP_STRIDE, 1};
}
__aicore__ inline BinaryRepeatParams BinaryRopeToFull()
{
    return {1, 1, 1, CONTIGUOUS_REPEAT_STRIDE, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline BinaryRepeatParams BinaryRopeToHalf()
{
    return {1, 1, 1, CAST_REPEAT_STRIDE, CAST_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE};
}
__aicore__ inline BinaryRepeatParams BinaryRopeCombine()
{
    return {1, 1, 1, CONTIGUOUS_REPEAT_STRIDE, CONTIGUOUS_REPEAT_STRIDE, CAST_REPEAT_STRIDE};
}
__aicore__ inline BrcbRepeatParams BrcbContig() { return {1, BLOCKS_PER_REPEAT}; }

// Byte offsets inside smallBuf. Keep the original allocation sizes and alignment.
constexpr uint32_t SMALL_BUF_SLOT_BYTES = 256;
constexpr uint32_t SMALL_BUF_WIDE_SLOT_BYTES = 2 * SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_RED_Q = 0;
constexpr uint32_t SB_RED_KV = SB_RED_Q + SMALL_BUF_WIDE_SLOT_BYTES;
constexpr uint32_t SB_RSTD = SB_RED_KV + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_BRCB_RSTD = SB_RSTD + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_Q_MAX = SB_BRCB_RSTD + SMALL_BUF_WIDE_SLOT_BYTES;
constexpr uint32_t SB_Q_SAFE_MAX = SB_Q_MAX + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_Q_INV = SB_Q_SAFE_MAX + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_BRCB_Q_INV = SB_Q_INV + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_KV_MAX = SB_BRCB_Q_INV + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_KV_CLIP_MAX = SB_KV_MAX + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_KV_NEG_CLIP_MAX = SB_KV_CLIP_MAX + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_KV_SCALE = SB_KV_NEG_CLIP_MAX + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_KV_SAFE_SCALE = SB_KV_SCALE + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_KV_INV_SCALE = SB_KV_SAFE_SCALE + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_BRCB_KV_INV = SB_KV_INV_SCALE + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_BRCB_KV_POS_CLIP = SB_BRCB_KV_INV + SMALL_BUF_WIDE_SLOT_BYTES;
constexpr uint32_t SB_BRCB_KV_NEG_CLIP = SB_BRCB_KV_POS_CLIP + SMALL_BUF_WIDE_SLOT_BYTES;
constexpr uint32_t SB_BRCB_SCALE_X = SB_BRCB_KV_NEG_CLIP + SMALL_BUF_WIDE_SLOT_BYTES;
constexpr uint32_t SB_ONES = SB_BRCB_SCALE_X + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_CONST127 = SB_ONES + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_CMP_MASK = SB_CONST127 + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SB_GATHER_OFF = SB_CMP_MASK + SMALL_BUF_SLOT_BYTES;
constexpr uint32_t SMALL_BUF_BYTES = SB_GATHER_OFF + SMALL_BUF_SLOT_BYTES;

// Offset of the FP32 KR temporary within the tile's workBuf.
constexpr uint32_t WORK_KR_ROW_SCRATCH_ELEMS = 256;
constexpr uint32_t WB_KR_F32_ELEM_OFFSET = TILE_ROWS * WORK_KR_ROW_SCRATCH_ELEMS;
static_assert(WB_KR_F32_ELEM_OFFSET + TILE_ROWS * ROPE_WIDTH <= TILE_ROWS * Q_WIDTH);
static_assert(MERGED_WIDTH == 656, "Merged cache rows contain KV, KR and four FP32 scales");
#endif // __CCE_AICORE__

} // namespace mla_prolog_norm_serial_const

#endif // MLA_PROLOG_NORM_SERIAL_CONST_H
