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
 * \file kda_layout_swap12_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/kda_layout_swap12_tiling.h (every field is int64_t, so no padding is required).
 */
#ifndef KDA_LAYOUT_SWAP12_TILING_DATA_H
#define KDA_LAYOUT_SWAP12_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct KdaLayoutSwap12TilingData {
    int64_t batch;
    int64_t firstDim;
    int64_t secondDim;
    int64_t tailDim;
    int64_t dataType;
    int64_t usedCoreNum;
};
#pragma pack()

#endif  // KDA_LAYOUT_SWAP12_TILING_DATA_H
