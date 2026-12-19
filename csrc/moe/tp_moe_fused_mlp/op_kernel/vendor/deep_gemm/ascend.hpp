/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 *
 * Vendored from deep-gemm-ascend (Ascend 950 / dav-3510 thin CANN SIMT/SIMD
 * helper headers) to keep the ACLNN tp_moe_fused_mlp op self-contained.
 */

#pragma once

#include <c_api/asc_simd.h>
#include <utils/debug/asc_assert.h>
#include "common.hpp"

// Device primitives, split by abstraction layer:
//   tile_ptr — operand_ptr / result_ptr (shape-carrying device pointers) + l*_ptr aliases
//   copy     — GM/L1/L0/UB data movement, scale-factor load, mad, quant-mode inference
//   sync     — intra-block / flag / ffts synchronization
#include "ascend/tile_ptr.hpp"
#include "ascend/copy.hpp"
#include "ascend/sync.hpp"

namespace deep_gemm {

// Read this core's 512B-aligned slice from launch_replicated() without emitting whole-struct DC_PRELOADI.
template <typename T>
__aicore__ __forceinline__ const T& get_replicated_args() {
    static_assert(sizeof(T) <= kArgCopyStrideBytes and alignof(T) <= kArgCopyStrideBytes and
                  kNumArgCopies > 0 and (kNumArgCopies & (kNumArgCopies - 1)) == 0);
    uint32_t idx = asc_get_block_idx();
    if DG_IS_AIV { idx = kNumAICores + idx * 2 + asc_get_sub_block_id(); }
    return *reinterpret_cast<const T*>(
        static_cast<uintptr_t>(get_para_base()) + (idx & (kNumArgCopies - 1)) * kArgCopyStrideBytes);
}

} // namespace deep_gemm
