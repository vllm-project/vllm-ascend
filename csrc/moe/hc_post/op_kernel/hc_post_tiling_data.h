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
 * \file hc_post_tiling_data.h
 * \brief Kernel side tiling data layout, must stay identical to the host tiling data defined in
 *        op_host/hc_post_tiling.h.
 *        The host side BEGIN_TILING_DATA_DEF only exists in op_host, so the kernel needs its own
 *        definition of the exact same layout (every field is int64_t, so the struct is naturally
 *        8-byte aligned and no padding is required).
 */
#ifndef HC_POST_TILING_DATA_H
#define HC_POST_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct HcPostTilingData {
    int64_t usedCoreNum;
    int64_t bsParam;
    int64_t hcParam;
    int64_t dParam;
    int64_t batchOneCore;
    int64_t batchOneCoreTail;
    int64_t frontCore;
    int64_t dSplitTime;
    int64_t dOnceDealing;
    int64_t dLastDealing;
};
#pragma pack()

#endif  // HC_POST_TILING_DATA_H
