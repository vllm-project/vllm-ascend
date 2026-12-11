// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#ifndef MLA_PROLOG_QC_QR_SPLIT_SERIAL_CONST_H
#define MLA_PROLOG_QC_QR_SPLIT_SERIAL_CONST_H

#include <cstddef>
#include <cstdint>

namespace MlaPrologQcQrSplitSerial {
constexpr size_t INPUT_MM_UQ_QR = 0;
constexpr size_t INPUT_ROPE_SIN = 1;
constexpr size_t INPUT_ROPE_COS = 2;
constexpr size_t INPUT_DEQUANT_SCALE_W = 3;
constexpr size_t INPUT_DEQUANT_SCALE_X = 4;
constexpr size_t OUTPUT_QC = 0;
constexpr size_t OUTPUT_QUERY_ROPE = 1;
constexpr size_t ATTR_NUM_HEADS = 0;
constexpr size_t ATTR_DIM_HEAD = 1;
constexpr size_t ATTR_DIM_ROPE = 2;
constexpr size_t ATTR_TOKEN_GROUP = 3;

constexpr uint32_t MAX_NUM_HEADS = 128;
constexpr uint32_t MAX_DIM_HEAD = 256;
constexpr uint32_t MAX_DIM_ROPE = 256;
constexpr uint32_t UB_BLOCK_BYTES = 32;
constexpr uint32_t BF16_PER_BLOCK = UB_BLOCK_BYTES / sizeof(uint16_t);
constexpr uint32_t FP32_PER_BLOCK = UB_BLOCK_BYTES / sizeof(float);
constexpr uint32_t I32_PER_BLOCK = UB_BLOCK_BYTES / sizeof(int32_t);
constexpr uint32_t FP32_PER_REPEAT = 64;
constexpr uint32_t BLOCKS_PER_REPEAT = FP32_PER_REPEAT / FP32_PER_BLOCK;
constexpr uint32_t CONTIGUOUS_REPEAT_STRIDE = 8;
constexpr uint32_t CAST_REPEAT_STRIDE = 4;
constexpr uint32_t MAX_VECTOR_REPEATS = 255;
constexpr uint32_t MAX_DMA_STRIDE = 65535;
constexpr uint64_t FULL_VECTOR_MASK = 0xFFFFFFFFFFFFFFFFULL;

constexpr uint32_t DOUBLE_BUFFER_NUM = 2;
constexpr uint32_t DEQUANT_OUT_BUFFER_NUM = 3;
constexpr uint32_t MAX_DEQUANT_TOKEN_GROUP = 16;
constexpr uint32_t ROPE_HEAD_CHUNK = 8;
constexpr uint32_t FAST_ROPE_DIM = 64;
constexpr uint32_t FAST_ROPE_HALF_DIM = FAST_ROPE_DIM / 2;
constexpr uint32_t ROPE_TRIG_BUFFER_COUNT = 2;
constexpr uint32_t ROPE_WORK_BUFFERS_PER_HEAD = 3;
constexpr uint32_t GATHER_EVEN_ELEMENTS = 1;
constexpr uint32_t GATHER_ODD_ELEMENTS = 2;

constexpr uint64_t HOST_RESERVED_UB = 4096;
constexpr uint64_t SCALE_X_QUEUE_RESERVE = 1024;
constexpr uint32_t PREFERRED_HEAD_DIVISOR = 12;
constexpr uint32_t MIN_SMALL_T_HEAD_CHUNK = 6;
} // namespace MlaPrologQcQrSplitSerial

#endif // MLA_PROLOG_QC_QR_SPLIT_SERIAL_CONST_H
