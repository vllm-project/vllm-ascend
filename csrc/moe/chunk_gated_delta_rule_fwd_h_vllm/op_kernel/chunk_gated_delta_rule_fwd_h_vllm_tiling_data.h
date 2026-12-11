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
 * \file chunk_gated_delta_rule_fwd_h_vllm_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host
 *        tiling data defined in op_host/chunk_gated_delta_rule_fwd_h_vllm_tiling.h.
 */
#ifndef CHUNK_GATED_DELTA_RULE_FWD_H_VLLM_TILING_DATA_H
#define CHUNK_GATED_DELTA_RULE_FWD_H_VLLM_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct ChunkGatedDeltaRuleFwdHVllmTilingData {
    int64_t batch;
    int64_t seqlen;
    int64_t kNumHead;
    int64_t vNumHead;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    bool useInitialState;
    bool storeFinalState;
    int64_t dataType;
    int64_t gDataType;
    int64_t stateDataType;
    bool hasGk;
    int64_t isVariedLen;
    int64_t shapeBatch;
    int64_t tokenBatch;
    bool useGk;
    int64_t vWorkspaceOffset;
    int64_t vUpdateWorkspaceOffset;
    int64_t kDecayWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t numSeqWorkspaceOffset;
    int64_t numChunksWorkspaceOffset;
    uint8_t ChunkGatedDeltaRuleFwdHVllmTilingData_PH[4];
};
#pragma pack()

#endif  // CHUNK_GATED_DELTA_RULE_FWD_H_VLLM_TILING_DATA_H
