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
 * \file KEY_POOL_tiling_datay.h
 * \brief
 */

#ifndef KEY_POOL_TILING_DATA_H
#define KEY_POOL_TILING_DATA_H
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

const uint32_t CMP_MAX_AIC_CORE_NUM = 36;
constexpr uint32_t BATCH_CONSISTENCY = 3;

namespace optiling {
struct KeyPoolSplitCoreParams {
    uint32_t mStart;
    uint32_t mEnd;
    uint32_t nStart;
    uint32_t nEnd;
    uint32_t kStart;
    uint32_t kEnd;
};

// 1. 基础参数结构体
struct KeyPoolBaseParams {
    uint32_t batchSize = 0;            // bastch size（批大小）
    uint32_t seqSize = 0;              // sequence size（kvs大小）
    uint32_t hiddenSize = 0;           // hidden size（隐藏层大小）
    uint32_t tokenSize = 0;            // token size = batchSize * seqSize(token总数：批大小x序列1长度)
    uint32_t headDim = 0;              // head size of kv
    uint32_t csSize = 0;               // Compress sequence len
    uint32_t cmpRatio = 4;             // Compress ratio
    uint32_t usedCoreNum = 0;          // 使用核数
    uint32_t nSize = 0;                // 控制v2积攒的轮数
    uint64_t stateCacheStrideDim0 = 0; // stateCache第0维的stride
    uint32_t kBaseNum = 0;
    uint32_t kBaseSize = 0;
    uint32_t coreGroupNum = 0;
    uint32_t mLoopNum = 0;
    uint32_t batchConsistency = 0;
    float normEps = 1e-6f;
    KeyPoolSplitCoreParams splitCoreParam[CMP_MAX_AIC_CORE_NUM];
};

struct KeyPoolPageAttentionParams {
    uint32_t blockNum = 0;
    uint32_t blockSize = 1;
    uint32_t maxBlockNumPerBatch = 1;
};

struct KeyPoolInnerSplitParams {
    uint32_t mBaseSize;
    uint32_t dBaseSize;
};

struct KeyPoolWorkspaceParams {
    uint32_t mm1KvResSize;
    uint32_t mm1ScoreResSize;
    uint32_t vec1ResSize;
    uint32_t vec1TailCacheSize;
    uint32_t dbWorkspaceRatio = 1;
    // 归一化 KV 暂存区单 AIV 槽长(元素数)。1:1(960) 下单个 AIV 一轮
    // 可分到超过 mBaseSize/cmpRatio 个完整窗口(多 batch 各带 cmpRatio-1 行历史时
    // 窗口数不受本轮 token 配额约束), 槽长按单 AIV 最大窗口数*cmpRatio*headDim 扩容。
    // 0=旧 tiling, kernel 回落 mm1KvResSize(与历史版本一致)
    uint64_t normKvSliceSize = 0;
};

struct KeyPoolTilingData {
    KeyPoolBaseParams baseParams;
    KeyPoolPageAttentionParams pageAttentionParams;
    KeyPoolInnerSplitParams innerSplitParams;
    KeyPoolWorkspaceParams workspaceParams;
};
} // namespace optiling

#endif // KEY_POOL_TILING_DATA_H
