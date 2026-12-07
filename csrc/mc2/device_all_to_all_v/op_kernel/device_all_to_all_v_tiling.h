// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#ifndef VLLM_ASCEND_DEVICE_ALL_TO_ALL_V_TILING_H
#define VLLM_ASCEND_DEVICE_ALL_TO_ALL_V_TILING_H

#include "kernel_tiling/kernel_tiling.h"

struct DeviceAllToAllVTilingData {
  Mc2InitTiling mc2InitTiling;
  Mc2CcTiling mc2CcTiling;
  uint32_t rankSize;
  uint32_t rowWidth;
  uint32_t dataType;
  uint32_t reserved;
};

#endif
