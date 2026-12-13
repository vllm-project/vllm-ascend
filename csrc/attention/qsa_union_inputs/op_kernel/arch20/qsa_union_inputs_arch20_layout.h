/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef QSA_UNION_INPUTS_ARCH20_LAYOUT_H
#define QSA_UNION_INPUTS_ARCH20_LAYOUT_H

// Plain constants shared by the Ascend310P kernel (qsa_union_inputs_kernel_arch20.h)
// and the host tiling (qsa_union_inputs_tiling.cpp), so that required_ub is computed
// from exactly the layout the kernel allocates.  No AscendC includes here.
#include <cstdint>
// The same helpers are called from aicore code (kernel) and from host tiling code.
#if defined(__CCE_AICORE__)
#define QSA_A20_INLINE __aicore__ inline
#else
#define QSA_A20_INLINE inline
#endif

namespace qsa_union_inputs_arch20_layout {
static constexpr uint32_t UNION_SIZE = 8;
static constexpr uint32_t WINDOW_SLOTS = 2048;          // blocks per processing window
static constexpr uint32_t TABLE_SLOTS = WINDOW_SLOTS + 8; // per-lane table: slots + trash (+alignment)
static constexpr uint32_t FILL_ELEMENTS = 1024;
static constexpr uint32_t VISIBLE_CHUNK = 2048;         // visible_lengths elements loaded per chunk
static constexpr uint32_t GROUPS_PER_WINDOW = 8;
static constexpr uint32_t META_LANES = GROUPS_PER_WINDOW * UNION_SIZE;
static constexpr uint32_t META_SLOTS = 824;             // see QsaUnionInputsKernelArch20::Meta*()
static constexpr uint32_t META_BYTES = META_SLOTS * 4;
static constexpr uint32_t RESERVED_UB_BYTES = 2048;

QSA_A20_INLINE uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

QSA_A20_INLINE uint32_t RowWindowElements(uint32_t input_groups)
{
    return AlignUp(input_groups, 8);                 // n8
}

QSA_A20_INLINE uint32_t RowStrideElements(uint32_t input_groups)
{
    // n8 + 8 at least; rounded to 16 so that the per-half vector counts (4 * stride) are multiples
    // of 64 (dav-m200 Compare/Select mis-handle a trailing partial repeat, observed 2026-12-08).
    return AlignUp(RowWindowElements(input_groups) + 8, 16);
}

QSA_A20_INLINE uint32_t RowArrayElements(uint32_t input_groups)
{
    return UNION_SIZE * RowStrideElements(input_groups);   // n
}

// UB bytes the kernel allocates for one core (must equal InitUb()).
inline uint64_t RequiredUbBytes(uint32_t input_groups, uint32_t output_width)
{
    const uint32_t n = RowArrayElements(input_groups);
    const uint32_t half = n / 2;
    const uint32_t maskStride0 = AlignUp(n / 8, 32);
    const uint32_t maskStride1 = AlignUp(n / 16, 32);
    uint64_t total = 0;
    total += static_cast<uint64_t>(UNION_SIZE) * TABLE_SLOTS * 4;        // lane tables
    total += static_cast<uint64_t>(output_width + 8) * 4;                 // union_idx tile (+trash)
    total += static_cast<uint64_t>(4 * output_width + 8) * 4;             // exact_mask tile (+trash)
    total += static_cast<uint64_t>(n) * 4 * 3;                            // S1 (lane offsets/compacted), A (v), C (rows/offsets)
    total += static_cast<uint64_t>(FILL_ELEMENTS) * 4;                    // fill
    total += static_cast<uint64_t>(half) * 4 * 2;                         // R1, R2
    total += static_cast<uint64_t>(VISIBLE_CHUNK + 8) * 4;                // visible chunk (+zero slot)
    total += META_BYTES;
    total += static_cast<uint64_t>(maskStride0) * 4 + static_cast<uint64_t>(maskStride1) * 10;  // Compare masks
    total += 64 * 4;                                                      // 64-lane masks
    return AlignUp(static_cast<uint32_t>(total), 32) + RESERVED_UB_BYTES;
}
}  // namespace qsa_union_inputs_arch20_layout

#endif  // QSA_UNION_INPUTS_ARCH20_LAYOUT_H
