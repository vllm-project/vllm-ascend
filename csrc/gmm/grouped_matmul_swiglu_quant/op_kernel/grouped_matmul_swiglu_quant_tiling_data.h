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
 * \file grouped_matmul_swiglu_quant_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/grouped_matmul_swiglu_quant_tiling.h.
 *        The Vllm suffix keeps these kernel side types distinct from the same-named global
 *        structures shipped inside the CANN kernel_tiling headers, which lack the swiglu limit
 *        field and would otherwise be picked up instead of the host layout.
 *        Each field is aligned to its own size and every struct is padded to 8 bytes.
 */
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_TILING_DATA_H
#define GROUPED_MATMUL_SWIGLU_QUANT_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct GMMSwigluBaseParamsVllm {
    uint32_t groupNum;
    uint32_t coreNum;
    uint32_t K;
    uint32_t N;
    uint32_t M;
    uint32_t baseM;
    uint32_t baseN;
    uint32_t mLimit;
    uint32_t workSpaceOffset1;
    uint32_t workSpaceOffset2;
    uint32_t quantGroupNum;
    float limited;
    uint8_t GMMSwigluBaseParamsVllm_PH[4];
};

struct GMMSwigluVllm {
    uint32_t maxProcessRowNum;
    uint32_t groupListLen;
    uint32_t tokenLen;
    uint8_t GMMSwigluVllm_PH[4];
};

struct GMMSwigluQuantTilingDataVllm {
    GMMSwigluBaseParamsVllm gmmSwigluBaseParams;
    GMMSwigluVllm gmmSwiglu;
    TCubeTiling mmTilingData;
};
#pragma pack()

#endif  // GROUPED_MATMUL_SWIGLU_QUANT_TILING_DATA_H
