/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_weight_nz_tensor_list_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/grouped_matmul_swiglu_quant_weight_nz_tensor_list_tiling.h.
 *        The host side BEGIN_TILING_DATA_DEF only exists in op_host, so the kernel needs its own
 *        definition of the exact same layout. Each field is aligned to its own size and every
 *        struct here is naturally 8-byte aligned.
 */
#ifndef GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_TENSOR_LIST_TILING_DATA_H
#define GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_TENSOR_LIST_TILING_DATA_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct GMMSwigluTensorListBaseParams {
    uint32_t groupNum;
    uint32_t coreNum;
    uint32_t K;
    uint32_t N;
    uint32_t M;
    uint32_t mLimit;
    uint64_t isPreFill;
};

struct GMMSwigluTensorList {
    uint32_t maxProcessRowNum;
    uint32_t groupListLen;
    uint32_t tokenLen;
    float swigluLimit;
};

struct GMMSwigluQuantTensorListTilingDataVllm {
    GMMSwigluTensorListBaseParams gmmSwigluTensorListBaseParams;
    GMMSwigluTensorList gmmSwigluTensorList;
    TCubeTiling mmTilingData;
};
#pragma pack()

#endif  // GROUPED_MATMUL_SWIGLU_QUANT_WEIGHT_NZ_TENSOR_LIST_TILING_DATA_H
