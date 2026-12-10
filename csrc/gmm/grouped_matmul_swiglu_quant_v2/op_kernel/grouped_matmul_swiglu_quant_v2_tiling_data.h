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
 * \file grouped_matmul_swiglu_quant_v2_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/grouped_matmul_swiglu_quant_v2_tiling.h.
 *        The Vllm suffix keeps these kernel side types distinct from the same-named global
 *        structures shipped inside the CANN kernel_tiling headers, which lack the swiglu limit
 *        field and would otherwise be picked up instead of the host layout.
 *        Each field is aligned to its own size and every struct is padded to 8 bytes.
 */
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_V2_TILING_DATA_H
#define GROUPED_MATMUL_SWIGLU_QUANT_V2_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct GMMSwigluQuantV2BaseParamsVllm {
    int64_t groupNum;
    int64_t coreNum;
    int64_t K;
    int64_t N;
    int64_t M;
    int64_t baseM;
    int64_t baseN;
    int64_t mLimit;
    int64_t workSpaceOffset1;
    int64_t workSpaceOffset2;
    int64_t quantGroupNum;
    int64_t isSingleTensor;
    int64_t groupListType;
    int64_t smoothScaleDimNum;
    int64_t singleN;
    float swigluLimit;
    uint8_t GMMSwigluQuantV2BaseParamsVllm_PH[4];
};

struct GMMSwigluQuantV2Vllm {
    int64_t maxProcessRowNum;
    int64_t groupListLen;
    int64_t tokenLen;
};

struct GMMSwigluQuantV2TilingDataVllm {
    GMMSwigluQuantV2BaseParamsVllm gmmSwigluQuantV2BaseParams;
    GMMSwigluQuantV2Vllm gmmSwigluQuantV2;
    TCubeTiling mmTilingData;
};

struct GMMSwigluQuantV2TilingFusionDataVllm {
    int64_t cubeBlockDim;
    int64_t vectorBlockDim;
    int64_t groupNum;
    int64_t K;
    int64_t N;
    int64_t M;
    int64_t ubFactorDimx;
    int64_t ubFactorDimy;
    int64_t actRight;
    int64_t groupListType;
    int8_t isSingleTensor;
    uint8_t swigluLimit_PH[3];
    float swigluLimit;
    TCubeTiling matmulTiling;
};
#pragma pack()

#endif  // GROUPED_MATMUL_SWIGLU_QUANT_V2_TILING_DATA_H
