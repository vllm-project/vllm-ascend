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
 * \file c8_kvcache.h
 * \brief
 */
#ifndef FUSED_SPARSE_ATTENTION_OVERLAP_C8_KVCACHE_H
#define FUSED_SPARSE_ATTENTION_OVERLAP_C8_KVCACHE_H

#include "kernel_operator.h"
#include "c8_common_arch35.h"

namespace BaseApi {
// The packed TND overload has one query end and one KV end. Both engines
// must skip the same -1 suffix or their cross-core events get out of step.
__aicore__ inline uint32_t ValidPrefix(AscendC::GlobalTensor<int32_t> &indices,
    uint64_t offset, uint32_t limit)
{
    if (limit == 0 || indices.GetValue(offset + limit - 1) >= 0) {
        return limit;
    }
    uint32_t lo = 0;
    while (lo < limit) {
        const uint32_t mid = lo + (limit - lo) / 2;
        if (indices.GetValue(offset + mid) >= 0) {
            lo = mid + 1;
        } else {
            limit = mid;
        }
    }
    return lo;
}

// Each query row spans all heads. The two vector cores split the output,
// with the first core taking the extra head when the head count is odd.
__aicore__ inline void SetQueryRow(regbaseutil::RunInfo &info, uint32_t row, uint32_t heads, uint32_t subBlock)
{
    const uint32_t first = (heads + 1) / 2;
    info.s1oIdx = row;
    info.mRealSize = heads;
    info.halfMRealSize = subBlock == 0 ? first : heads - first;
    info.vec2MBaseSize = info.halfMRealSize;
    info.attentionOutOffset = (static_cast<int64_t>(row) * heads + (subBlock == 0 ? 0 : first)) * QSFA_NOPE_DIM;
}
}  // namespace BaseApi

#endif  // FUSED_SPARSE_ATTENTION_OVERLAP_C8_KVCACHE_H
