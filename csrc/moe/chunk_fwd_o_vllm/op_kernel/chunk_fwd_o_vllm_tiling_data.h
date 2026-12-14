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
 * \file chunk_fwd_o_vllm_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host
 *        tiling data defined in op_host/chunk_fwd_o_vllm_tiling.h.
 */
#ifndef CHUNK_FWD_O_VLLM_TILING_DATA_H
#define CHUNK_FWD_O_VLLM_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct ChunkFwdOVllmTilingData {
    int64_t shapeBatch;
    int64_t seqlen;
    int64_t kNumHead;
    int64_t vNumHead;
    int64_t kHeadDim;
    int64_t vHeadDim;
    int64_t chunkSize;
    int64_t isVariedLen;
    int64_t tokenBatch;
    int64_t dataType;
    int64_t gDataType;
    int64_t vWorkspaceOffset;
    int64_t hWorkspaceOffset;
    int64_t attnWorkspaceOffset;
    int64_t aftermaskWorkspaceOffset;
    int64_t maskWorkspaceOffset;
    float scale;
    uint8_t ChunkFwdOVllmTilingData_PH[4];
};
#pragma pack()

#endif  // CHUNK_FWD_O_VLLM_TILING_DATA_H
