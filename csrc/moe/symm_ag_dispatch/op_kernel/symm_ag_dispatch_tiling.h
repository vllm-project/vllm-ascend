/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#ifndef SYMM_AG_DISPATCH_TILING_H
#define SYMM_AG_DISPATCH_TILING_H

#include <stdint.h>

struct SymmAgDispatchTilingData {
    uint64_t peer_ptrs[8];
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint32_t m_pad;
    uint32_t m_loc;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t num_experts;
    uint32_t max_m_pad;
    uint32_t ids_is_int64;
    uint32_t _pad;
};

static_assert(sizeof(SymmAgDispatchTilingData) == 104,
              "SymmAgDispatchTilingData size mismatch");

#endif  // SYMM_AG_DISPATCH_TILING_H
