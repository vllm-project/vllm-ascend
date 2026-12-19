/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPARSE_FLASH_MLA_INT8_KV_TEMPLATE_TILING_KEY_H
#define SPARSE_FLASH_MLA_INT8_KV_TEMPLATE_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(SparseFlashMlaInt8Kv,
                      ASCENDC_TPL_BOOL_DECL(HEAD_RATIO_ONE, 0, 1),
                      ASCENDC_TPL_BOOL_DECL(BATCH_CONSISTENCY, 0, 1));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_BOOL_SEL(HEAD_RATIO_ONE, 0, 1),
                         ASCENDC_TPL_BOOL_SEL(BATCH_CONSISTENCY, 0, 1)));

#endif
