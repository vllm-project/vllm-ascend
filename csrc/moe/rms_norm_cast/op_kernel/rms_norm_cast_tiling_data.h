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
 * \file rms_norm_cast_tiling_data.h
 * \brief Kernel side mirror of the host tiling data defined in op_host/rms_norm_cast_tiling.h.
 *        Field offsets and 8-byte tail alignment must stay identical to the host definition.
 */
#ifndef RMS_NORM_CAST_TILING_DATA_H
#define RMS_NORM_CAST_TILING_DATA_H

#include <cstdint>

#pragma pack(1)
struct RmsNormCastTilingData {
    uint32_t num_row;
    uint32_t num_col;
    uint32_t num_col_aligned;
    uint32_t rows_per_core;
    float inv_num_col;
    float epsilon;
};
#pragma pack()

#endif  // RMS_NORM_CAST_TILING_DATA_H
