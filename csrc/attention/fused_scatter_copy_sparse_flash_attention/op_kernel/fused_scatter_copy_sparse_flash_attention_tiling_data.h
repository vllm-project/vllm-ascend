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
 * \file fused_scatter_copy_sparse_flash_attention_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/fused_scatter_copy_sparse_flash_attention_tiling.h and
 *        op_host/fused_scatter_copy_sparse_flash_attention_tiling_impl.h.
 *        Each field is aligned to its own size and every struct is padded to 8 bytes,
 *        mirroring the layout generated from the host TILING_DATA_FIELD_DEF macros.
 */
#ifndef FUSED_SCATTER_COPY_SPARSE_FLASH_ATTENTION_TILING_DATA_H
#define FUSED_SCATTER_COPY_SPARSE_FLASH_ATTENTION_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct FusedScatterCopySparseFlashAttentionBaseParamsMla {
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
    uint8_t sparseBlockSize_PH[4];
    int64_t sparseBlockSize;
    uint32_t sparseBlockCount;
    uint8_t FusedScatterCopySparseFlashAttentionBaseParamsMla_PH[4];
};

struct FusedScatterCopySparseFlashAttentionSplitKVParamsMla {
    uint32_t s2;
    uint32_t accumOutSize;
    uint32_t logSumExpSize;
    uint8_t FusedScatterCopySparseFlashAttentionSplitKVParamsMla_PH[4];
};

struct FusedScatterCopySparseFlashAttentionSingleCoreParamsMla {
    uint32_t usedCoreNum;
    uint8_t FusedScatterCopySparseFlashAttentionSingleCoreParamsMla_PH[4];
};

struct FusedScatterCopySparseFlashAttentionSingleCoreTensorSizeMla {
    uint32_t mmResUbSize;
    uint32_t bmm2ResUbSize;
};

struct FusedScatterCopySparseFlashAttentionInnerSplitParams {
    uint32_t mBaseSize;
    uint32_t s2BaseSize;
};

struct FusedScatterCopySparseFlashAttentionTilingData {
    FusedScatterCopySparseFlashAttentionBaseParamsMla baseParams;
    FusedScatterCopySparseFlashAttentionSplitKVParamsMla splitKVParams;
    FusedScatterCopySparseFlashAttentionSingleCoreParamsMla singleCoreParams;
    FusedScatterCopySparseFlashAttentionSingleCoreTensorSizeMla singleCoreTensorSize;
    FusedScatterCopySparseFlashAttentionInnerSplitParams innerSplitParams;
    uint32_t copyCap;
    uint32_t missCap;
    uint32_t hbmMaxBlockNum;
    uint32_t dramMaxBlockNum;
};
#pragma pack()

#endif  // FUSED_SCATTER_COPY_SPARSE_FLASH_ATTENTION_TILING_DATA_H
