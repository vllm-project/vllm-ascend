/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file c8_common_arch35.h
 * \brief
 */
#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_C8_COMMON_ARCH35_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_C8_COMMON_ARCH35_H
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"

// The installed AscendC package flattens each dependency's op_kernel directory.
#if __has_include("../sparse_flash_attention_vllm/arch35/util_regbase.h")
#include "../sparse_flash_attention_vllm/arch35/util_regbase.h"
#elif __has_include("../sparse_flash_attention_vllm/arch35/common/util_regbase.h")
#include "../sparse_flash_attention_vllm/arch35/common/util_regbase.h"
#elif __has_include("../../sparse_flash_attention_vllm/op_kernel/arch35/util_regbase.h")
#include "../../sparse_flash_attention_vllm/op_kernel/arch35/util_regbase.h"
#else
#include "../../../../sparse_flash_attention_vllm/op_kernel/arch35/util_regbase.h"
#endif

#if __has_include("../common/buffer.h")
#include "../common/buffer.h"
#elif __has_include("../common/op_kernel/buffer.h")
#include "../common/op_kernel/buffer.h"
#elif __has_include("../../common/op_kernel/buffer.h")
#include "../../common/op_kernel/buffer.h"
#else
#include "../../../../common/op_kernel/buffer.h"
#endif
#if __has_include("../common/buffer_manager.h")
#include "../common/buffer_manager.h"
#elif __has_include("../common/op_kernel/buffer_manager.h")
#include "../common/op_kernel/buffer_manager.h"
#elif __has_include("../../common/op_kernel/buffer_manager.h")
#include "../../common/op_kernel/buffer_manager.h"
#else
#include "../../../../common/op_kernel/buffer_manager.h"
#endif
#if __has_include("../common/buffers_policy.h")
#include "../common/buffers_policy.h"
#elif __has_include("../common/op_kernel/buffers_policy.h")
#include "../common/op_kernel/buffers_policy.h"
#elif __has_include("../../common/op_kernel/buffers_policy.h")
#include "../../common/op_kernel/buffers_policy.h"
#else
#include "../../../../common/op_kernel/buffers_policy.h"
#endif

constexpr uint64_t BLOCK_BYTE = 32;
constexpr uint32_t NEGATIVE_MIN_VALUE_FP32 = 0xFF7FFFFF;

constexpr uint32_t BUFFER_SIZE_16K = 16384; // 16384表示16 * 1024
constexpr uint32_t BUFFER_SIZE_32K = 32768; // 32768表示32 * 1024
constexpr uint32_t BUFFER_SIZE_128K = 131072; // 131072表示128 * 1024

constexpr uint32_t L0AB_SHARED_SIZE_64K = 65536; // 65536表示64*1024
constexpr uint32_t L0C_SHARED_SIZE_256K = 262144; // 262144表示256 * 1024

constexpr uint32_t CV_RATIO = 2;
constexpr uint64_t SYNC_MODE = 4;

namespace BaseApi {
constexpr uint32_t QSFA_NOPE_DIM = 512;
constexpr uint32_t QSFA_ROPE_DIM = 64;
constexpr uint32_t C8_QUERY_DIM = QSFA_NOPE_DIM + QSFA_ROPE_DIM;
constexpr uint32_t C8_PACKED_BYTES = QSFA_NOPE_DIM + 2 * QSFA_ROPE_DIM + 4 * sizeof(float);
constexpr uint32_t C8_LOCAL_BYTES = (C8_PACKED_BYTES + 31) / 32 * 32;  // Each packed row is padded to 32 bytes in UB.

__aicore__ constexpr uint64_t Align2Func(uint64_t data) {
    return (data + 1UL) >> 1UL << 1UL; // 向上2对齐, +1移位2
}

__aicore__ constexpr uint64_t Align8Func(uint64_t data) {
    return (data + 7UL) >> 3UL << 3UL; // 向上8对齐, +7移位3
}

__aicore__ constexpr uint64_t Align16Func(uint64_t data) {
    return (data + 15UL) >> 4UL << 4UL; // 向上16对齐, +15移位4
}

__aicore__ constexpr uint64_t Align64Func(uint64_t data) {
    return (data + 63UL) >> 6UL << 6UL; // 向上64对齐, +63移位6
}
}

#endif //FUSED_SPARSE_ATTENTION_OVERLAP_C8_COMMON_ARCH35_H
