// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

struct ScatterIoFromStagingC8PlanTilingData {
    uint32_t usedCoreNum;
    uint32_t batchSize;
    uint32_t hbmMaxBlocks;
    uint32_t physicalBlocks;
    uint32_t stagingTokens;
    uint32_t recordCapacity;
    uint32_t routeCapacity;
    uint32_t resolveSlots;
};
