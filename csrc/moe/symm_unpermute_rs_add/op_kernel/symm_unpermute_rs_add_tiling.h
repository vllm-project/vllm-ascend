/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#ifndef SYMM_UNPERMUTE_RS_ADD_TILING_H
#define SYMM_UNPERMUTE_RS_ADD_TILING_H

#include <stdint.h>

struct SymmUnpermuteRsAddTilingData {
    uint64_t peer_ptrs[8];
    uint32_t rank_idx;
    uint32_t num_ranks;
    uint32_t m_pad;
    uint32_t m_loc;
    uint32_t hidden;
    uint32_t top_k;
    uint32_t max_m_pad;
    uint32_t has_shared_out;
};

static_assert(sizeof(SymmUnpermuteRsAddTilingData) == 96,
              "SymmUnpermuteRsAddTilingData size mismatch");

#endif // SYMM_UNPERMUTE_RS_ADD_TILING_H
