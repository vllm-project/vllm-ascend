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
 * \file sparse_flash_mla_vllm_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/sparse_flash_mla_vllm_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef SPARSE_FLASH_MLA_VLLM_TILING_DATA_H
#define SPARSE_FLASH_MLA_VLLM_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct SparseFlashMlaVllmSwaParams {
    uint32_t batchSize;
    uint32_t qSeqSize;
    uint32_t kvSeqSize;
    uint8_t paBlockSize_PH[4];
    int64_t paBlockSize;
    int64_t oriBlockSize;
    int64_t cmpBlockSize;
    uint32_t oriMaxBlockNumPerBatch;
    uint32_t nNumOfQInOneGroup;
    uint32_t actualLenDimsQ;
    uint32_t actualLenDimsKV;
    float softmaxScale;
    uint32_t outputLayout;
    uint64_t oriMaskMode;
    int64_t oriKvStride0;
    int64_t oriWinLeft;
    int64_t oriWinRight;
    int64_t sparseBlockSize;
    uint32_t oriSparseBlockCount;
    uint8_t topkValueMode_PH[4];
    int64_t topkValueMode;
    uint32_t usedCoreNum;
    uint32_t mmResUbSize;
    uint32_t bmm2ResUbSize;
    uint32_t returnSoftmaxLse;
    uint32_t mBaseSize;
    uint32_t s2BaseSize;
    uint32_t actualLenDimsOriKV;
    uint32_t actualLenDimsCmpKV;
    uint32_t cmpResidualKVSize;
    uint32_t kvHeadNum;
    uint32_t oriKeyStride0;
    uint32_t hasOriSparseIndices;
    uint32_t oriSparseIndexWidth;
    uint8_t SparseFlashMlaVllmSwaParams_PH[4];
};
struct SparseFlashMlaVllmCmpParams {
    uint32_t cmpMaxBlockNumPerBatch;
    uint32_t sparseBlockCount;
    int64_t cmpRatio;
    uint64_t cmpMaskMode;
    int64_t cmpKvStride0;
    uint32_t cmpSparseBlockCount;
    uint32_t cmpKvSeqSize;
    uint32_t cmpKeyStride0;
    uint8_t SparseFlashMlaVllmCmpParams_PH[4];
};
struct SparseFlashMlaVllmTilingData {
    SparseFlashMlaVllmSwaParams baseParams;
    SparseFlashMlaVllmCmpParams cmpParams;
};
#pragma pack()

#endif  // SPARSE_FLASH_MLA_VLLM_TILING_DATA_H
