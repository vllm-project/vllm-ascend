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
 * \file fused_sparse_attention_overlap_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/fused_sparse_attention_overlap_tiling.h.
 *        Each field is aligned to its own size and every struct is padded to 8 bytes,
 *        mirroring the layout generated from the host TILING_DATA_FIELD_DEF macros.
 */
#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_TILING_DATA_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct FusedSparseAttentionOverlapBaseParamsMla {
    uint32_t batchSize;
    uint32_t seqSize;
    uint32_t qSeqSize;
    uint8_t blockSize_PH[4];
    int64_t blockSize;
    uint32_t maxBlockNumPerBatch;
    float scaleValue;
    uint32_t nNumOfQInOneGroup;
    uint32_t actualLenDimsQ;
    uint32_t actualLenDimsKV;
    uint32_t outputLayout;
    uint32_t sparseMode;
    uint8_t preTokens_PH[4];
    int64_t preTokens;
    int64_t nextTokens;
    uint32_t attentionMode;
    uint32_t returnSoftmaxLse;
    int64_t sparseBlockSize;
    uint32_t sparseBlockCount;
    uint32_t selectionBlockTableStride;
    uint32_t selectionStatusStride;
    uint32_t selectionMembershipStride;
    uint32_t isActualLenDimsNull;
    uint32_t isActualLenDimsKVNull;
};

struct FusedSparseAttentionOverlapSplitKVParamsMla {
    uint32_t s2;
    uint32_t accumOutSize;
    uint32_t logSumExpSize;
    uint8_t FusedSparseAttentionOverlapSplitKVParamsMla_PH[4];
};

struct FusedSparseAttentionOverlapSingleCoreParamsMla {
    uint32_t usedCoreNum;
    uint8_t FusedSparseAttentionOverlapSingleCoreParamsMla_PH[4];
};

struct FusedSparseAttentionOverlapSingleCoreTensorSizeMla {
    uint32_t mmResUbSize;
    uint32_t bmm2ResUbSize;
};

struct FusedSparseAttentionOverlapInnerSplitParams {
    uint32_t mBaseSize;
    uint32_t s2BaseSize;
};

struct FusedSparseAttentionOverlapTilingDataMla {
    FusedSparseAttentionOverlapBaseParamsMla baseParams;
    FusedSparseAttentionOverlapSplitKVParamsMla splitKVParams;
    FusedSparseAttentionOverlapSingleCoreParamsMla singleCoreParams;
    FusedSparseAttentionOverlapSingleCoreTensorSizeMla singleCoreTensorSize;
    FusedSparseAttentionOverlapInnerSplitParams innerSplitParams;
};
#pragma pack()

#endif  // FUSED_SPARSE_ATTENTION_OVERLAP_TILING_DATA_H
