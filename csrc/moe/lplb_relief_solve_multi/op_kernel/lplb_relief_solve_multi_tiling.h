/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lplb_relief_solve_multi_tiling.h
 * \brief
 */

#ifndef LPLB_RELIEF_SOLVE_MULTI_TILING_H
#define LPLB_RELIEF_SOLVE_MULTI_TILING_H

#include <cstdint>

struct LplbReliefSolveMultiTilingData {
    int32_t g;       // max ranks (capture-time capacity; active g comes from meta)
    int32_t E;       // logical experts (static: hist width)
    int32_t entries;  // max plan entries (active entries comes from meta)
    int32_t moves;    // max move list length (active moves comes from meta)
    int32_t nw;       // max weight slots (active nw comes from meta)
    int32_t passes;
};

#endif  // LPLB_RELIEF_SOLVE_MULTI_TILING_H
