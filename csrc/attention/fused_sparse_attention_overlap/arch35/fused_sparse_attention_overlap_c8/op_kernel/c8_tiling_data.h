// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#pragma once
#include <cstdint>

struct FusedSparseAttentionOverlapC8TilingData {
    uint32_t qSeqSize;
    uint32_t seqSize;
    uint32_t nNumOfQInOneGroup;
    uint32_t sparseBlockCount;
    uint32_t hisparseHostRows;
    uint32_t planStride;
    uint32_t usedCoreNum;
    float scaleValue;
};
