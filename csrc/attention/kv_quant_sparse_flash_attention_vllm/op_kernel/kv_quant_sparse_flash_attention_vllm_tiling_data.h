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
 * \file kv_quant_sparse_flash_attention_vllm_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/kv_quant_sparse_flash_attention_vllm_tiling.h. Every nested struct is padded to
 *        8-byte alignment, so the outer struct needs no extra padding.
 */
#ifndef KV_QUANT_SPARSE_FLASH_ATTENTION_VLLM_TILING_DATA_H
#define KV_QUANT_SPARSE_FLASH_ATTENTION_VLLM_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct KvQuantSparseFlashAttentionVllmBaseParamsMla {
    uint32_t batchSize;
    uint32_t seqSize;
    uint32_t qSeqSize;
    uint8_t blockSize_PH[4];
    int64_t blockSize;
    uint32_t maxBlockNumPerBatch;
    uint32_t actualLenDimsQ;
    uint32_t actualLenDimsKV;
    float scaleValue;
    uint32_t nNumOfQInOneGroup;
    uint32_t outputLayout;
    uint32_t sparseMode;
    uint8_t sparseBlockSize_PH[4];
    int64_t sparseBlockSize;
    uint32_t sparseBlockCount;
    uint8_t dSizeVInput_PH[4];
    int64_t dSizeVInput;
    uint32_t isActualLenDimsNull;
    uint32_t isActualLenDimsKVNull;
    uint32_t returnSoftmaxLse;
    uint8_t KvQuantSparseFlashAttentionVllmBaseParamsMla_PH[4];
};

struct KvQuantSparseFlashAttentionVllmSplitKVParamsMla {
    uint32_t s2;             // S2切分份数
    uint32_t accumOutSize;   // FD workspace
    uint32_t logSumExpSize;  // FD workspace
    uint8_t KvQuantSparseFlashAttentionVllmSplitKVParamsMla_PH[4];
};

struct KvQuantSparseFlashAttentionVllmSingleCoreParamsMla {
    uint32_t usedCoreNum;
    uint8_t KvQuantSparseFlashAttentionVllmSingleCoreParamsMla_PH[4];
};

struct KvQuantSparseFlashAttentionVllmSingleCoreTensorSizeMla {
    uint32_t mmResUbSize;
    uint32_t bmm2ResUbSize;
};

struct KvQuantSparseFlashAttentionVllmInnerSplitParams {
    uint32_t mBaseSize;
    uint32_t s2BaseSize;
};

struct KvQuantSparseFlashAttentionVllmTilingDataMla {
    KvQuantSparseFlashAttentionVllmBaseParamsMla baseParams;
    KvQuantSparseFlashAttentionVllmSplitKVParamsMla splitKVParams;
    KvQuantSparseFlashAttentionVllmSingleCoreParamsMla singleCoreParams;
    KvQuantSparseFlashAttentionVllmSingleCoreTensorSizeMla singleCoreTensorSize;
    KvQuantSparseFlashAttentionVllmInnerSplitParams innerSplitParams;
};
#pragma pack()

#endif  // KV_QUANT_SPARSE_FLASH_ATTENTION_VLLM_TILING_DATA_H
