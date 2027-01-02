// Copyright (c) 2026 Huawei Technologies Co., Ltd.
#pragma once

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(A5AivDelayTilingData)
TILING_DATA_FIELD_DEF(int64_t, delayUs);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(A5AivDelay, A5AivDelayTilingData)
}  // namespace optiling
