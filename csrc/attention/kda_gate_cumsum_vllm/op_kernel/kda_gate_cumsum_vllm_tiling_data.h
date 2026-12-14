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
 * \file kda_gate_cumsum_vllm_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/kda_gate_cumsum_vllm_tiling.h. The float field at offset 112 is followed by a
 *        4-byte padding so that usedCoreNum keeps 8-byte alignment.
 */
#ifndef KDA_GATE_CUMSUM_VLLM_TILING_DATA_H
#define KDA_GATE_CUMSUM_VLLM_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct KdaGateCumsumVllmTilingData {
    int64_t batch;
    int64_t t;
    int64_t hv;
    int64_t k;
    int64_t rank;
    int64_t layout;
    int64_t chunkSize;
    int64_t seqNum;
    int64_t hasCuSeqlens;
    int64_t hasALog;
    int64_t hasDtBias;
    int64_t dataType;
    int64_t useGateInKernel;
    int64_t safeGate;
    float lowerBound;
    uint8_t usedCoreNum_PH[4];
    int64_t usedCoreNum;
};
#pragma pack()

#endif  // KDA_GATE_CUMSUM_VLLM_TILING_DATA_H
