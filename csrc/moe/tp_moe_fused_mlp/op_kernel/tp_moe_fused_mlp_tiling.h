/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#ifndef TP_MOE_FUSED_MLP_TILING_H
#define TP_MOE_FUSED_MLP_TILING_H

#include <stdint.h>

struct TpMoeFusedMlpTilingData {
    uint32_t num_experts;
    float activation_clamp;
    uint32_t hidden;
    uint32_t inter;
};

static_assert(sizeof(TpMoeFusedMlpTilingData) == 16,
              "TpMoeFusedMlpTilingData size mismatch");

#endif  // TP_MOE_FUSED_MLP_TILING_H
