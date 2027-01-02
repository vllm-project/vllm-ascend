/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_TILING_H
#define FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_TILING_H

#include <cstdint>

#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"

namespace optiling {

struct FusedCurrentGatedDeltaRuleReplayssmCompileInfo {
    uint32_t reserved = 0;
};

ge::graphStatus FusedCurrentGatedDeltaRuleReplayssmTilingFunc(gert::TilingContext *context);
ge::graphStatus TilingPrepareForFusedCurrentGatedDeltaRuleReplayssm(gert::TilingParseContext *context);

} // namespace optiling

#endif // FUSED_CURRENT_GATED_DELTA_RULE_REPLAYSSM_TILING_H
