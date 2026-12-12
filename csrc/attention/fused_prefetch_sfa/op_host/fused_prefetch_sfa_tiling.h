/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "../../kv_quant_sparse_flash_attention_vllm/op_host/kv_quant_sparse_flash_attention_vllm_tiling.h"
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FusedPrefetchSFAParams)
TILING_DATA_FIELD_DEF(uint64_t, hostAddress)
TILING_DATA_FIELD_DEF(uint64_t, hotStrideBytes)
TILING_DATA_FIELD_DEF(uint32_t, hostRows)
TILING_DATA_FIELD_DEF(uint32_t, hotRows)
TILING_DATA_FIELD_DEF(uint32_t, hotBlockRows)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(FusedPrefetchSFAParamsOp, FusedPrefetchSFAParams)

// The vector service consumes the existing QSFA tiling type.
REGISTER_TILING_DATA_CLASS(KvQuantSparseFlashAttentionVllmTilingDataMlaOp, KvQuantSparseFlashAttentionVllmTilingDataMla)

BEGIN_TILING_DATA_DEF(FusedPrefetchSFATilingDataMla)
TILING_DATA_FIELD_DEF_STRUCT(KvQuantSparseFlashAttentionVllmTilingDataMla, attention);
TILING_DATA_FIELD_DEF_STRUCT(FusedPrefetchSFAParams, prefetch);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(FusedPrefetchSFA, FusedPrefetchSFATilingDataMla)
}  // namespace optiling
