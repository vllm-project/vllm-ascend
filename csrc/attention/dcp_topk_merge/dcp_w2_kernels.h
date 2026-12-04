// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

extern "C" void launch_dcp_pack_sorted_4b(
    void* indices, void* scores, void* packed,
    uint32_t rows, uint32_t idxRowStride, uint32_t idxColStride,
    uint32_t scoreRowStride, uint32_t scoreColStride,
    uint32_t blockDim, void* stream);

extern "C" void launch_dcp_pack_sorted_8b(
    void* indices, void* scores, void* packed,
    uint32_t rows, uint32_t idxRowStride, uint32_t idxColStride,
    uint32_t scoreRowStride, uint32_t scoreColStride,
    uint32_t worldSize, uint32_t rank, uint32_t interleave, uint32_t isBf16,
    uint32_t blockDim, void* stream);

extern "C" void launch_dcp_merge_owner_prefix_4b(
    void* packed, void* output, void* localLen,
    uint32_t rows, uint32_t worldSize, uint32_t ownerRank, uint32_t interleave,
    uint32_t blockDim, void* stream);

extern "C" void launch_dcp_merge_owner_prefix_8b(
    void* packed, void* output, void* localLen,
    uint32_t rows, uint32_t worldSize, uint32_t ownerRank, uint32_t interleave,
    uint32_t blockDim, void* stream);
