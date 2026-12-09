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
 * \file copy_and_expand_eagle_inputs_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host
 *        tiling data defined in op_host/copy_and_expand_eagle_inputs_tiling.h.
 */
#ifndef COPY_AND_EXPAND_EAGLE_INPUTS_TILING_DATA_H
#define COPY_AND_EXPAND_EAGLE_INPUTS_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct CopyAndExpandEagleInputsTilingData {
    uint32_t usedCoreNum;
    uint32_t numReqs;
    uint32_t reqsPerCore;
    uint32_t remainderReqs;
    int32_t paddingTokenId;
    int32_t parallelDraftingTokenId;
    uint32_t numPaddingSlotsPerReq;
    uint32_t totalInputTokens;
    uint32_t shiftInputIds;
    uint32_t totalDraftTokens;
};
#pragma pack()

#endif  // COPY_AND_EXPAND_EAGLE_INPUTS_TILING_DATA_H
