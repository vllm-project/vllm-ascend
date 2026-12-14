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
 * \file add_rms_norm_bias_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host
 *        tiling data defined in op_host/add_rms_norm_bias_tiling.h.
 */
#ifndef ADD_RMS_NORM_BIAS_TILING_DATA_H
#define ADD_RMS_NORM_BIAS_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct AddRMSNormBiasTilingData {
    uint32_t num_row;
    uint32_t num_col;
    uint32_t block_factor;
    uint32_t row_factor;
    uint32_t ub_factor;
    float epsilon;
    float avg_factor;
    uint32_t num_col_align;
    uint32_t last_block_factor;
    uint32_t row_loop;
    uint32_t last_block_row_loop;
    uint32_t row_tail;
    uint32_t last_block_row_tail;
    uint32_t mul_loop_fp32;
    uint32_t mul_tail_fp32;
    uint32_t dst_rep_stride_fp32;
    uint32_t mul_loop_fp16;
    uint32_t mul_tail_fp16;
    uint32_t dst_rep_stride_fp16;
    uint32_t is_performance;
    uint32_t nullptr_beta;
    uint8_t AddRMSNormBiasTilingData_PH[4];
};

struct AddRMSNormBiasRegbaseTilingData {
    uint32_t numRow;
    uint32_t numCol;
    uint32_t numColAlign;
    uint32_t blockFactor;
    uint32_t rowFactor;
    uint32_t ubFactor;
    float epsilon;
    float avgFactor;
    uint32_t ubLoop;
    uint32_t colBuferLength;
    uint32_t multiNNum;
    uint32_t isNddma;
    uint32_t nullptr_beta;
    uint8_t AddRMSNormBiasRegbaseTilingData_PH[4];
};

struct AddRMSNormBiasRegbaseRFullLoadTilingData {
    uint64_t numRow;
    uint64_t numCol;
    uint64_t numColAlign;
    uint64_t blockFactor;
    uint64_t rowFactor;
    uint64_t binAddQuotient;
    float epsilon;
    float avgFactor;
    uint32_t nullptr_beta;
    uint8_t AddRMSNormBiasRegbaseRFullLoadTilingData_PH[4];
};
#pragma pack()

#endif  // ADD_RMS_NORM_BIAS_TILING_DATA_H
