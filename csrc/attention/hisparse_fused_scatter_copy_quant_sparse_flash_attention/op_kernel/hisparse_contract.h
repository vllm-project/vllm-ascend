/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hisparse_contract.h
 * \brief
 */

#ifndef HISPARSE_QUANT_SFA_CONTRACT_H
#define HISPARSE_QUANT_SFA_CONTRACT_H

#include <cstdint>

#ifdef __CCE_AICORE__
#define HISPARSE_COPY_SFA_C8_CONTRACT_INLINE __aicore__ inline
#else
#define HISPARSE_COPY_SFA_C8_CONTRACT_INLINE constexpr
#endif

namespace hisparse_detail {
constexpr uint32_t TOPK_CAPACITY = 2048;
constexpr uint32_t COPY_CAPACITY = 32768;
constexpr uint32_t MAX_QUERY_COUNT = 16;
constexpr int64_t MAX_KV_BLOCK_SIZE = 4096;
constexpr uint32_t A5_S2_TILE = 128;
constexpr uint32_t QUERY_TILE_SIZE = 64;
constexpr uint32_t KV_HEAD_COUNT = 1;
constexpr uint32_t PACKED_KV_ROW_BYTES = 656;
constexpr uint32_t ALIGNED_KV_ROW_BYTES = 672;
constexpr uint32_t KV_ROW_PADDING_BYTES = ALIGNED_KV_ROW_BYTES - PACKED_KV_ROW_BYTES;
constexpr uint32_t QUERY_DIM = 576;
constexpr uint32_t ATTENTION_OUTPUT_DIM = 512;
constexpr uint32_t ROPE_DIM = 64;
constexpr uint32_t QUERY_ELEMENT_BYTES = 2;
constexpr uint32_t DATA_BLOCK_BYTES = 32;
constexpr uint32_t C8_QUANT_GROUP_SIZE = 128;
constexpr uint32_t SCALE_ELEMENT_BYTES = 4;
constexpr uint32_t FUSED_MISS_CAPACITY = 512;
constexpr uint32_t ATTENTION_PIPELINE_STAGE_COUNT = 3;
constexpr uint32_t MIN_QUERY_HEAD_COUNT = 1;
constexpr uint32_t MAX_QUERY_HEAD_COUNT = 128;
constexpr uint32_t SPLIT_HEAD_PARTITION_SIZE = MAX_QUERY_HEAD_COUNT / 2;
constexpr int32_t NULL_BLOCK_ID = 0;
static_assert(MAX_QUERY_COUNT * TOPK_CAPACITY <= COPY_CAPACITY,
    "the copy list must support a full request TopK union");

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE bool IsSupportedKvBlockSize(int64_t rows)
{
    return rows > 0 && rows <= MAX_KV_BLOCK_SIZE && (rows & (rows - 1)) == 0;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE int64_t DensePageBytes(int64_t rows)
{
    return rows * PACKED_KV_ROW_BYTES;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE bool IsQueryPadding(int32_t previous, int32_t end)
{
    return end == 0 || end == previous;
}

static_assert(QUERY_DIM == ATTENTION_OUTPUT_DIM + ROPE_DIM,
    "query dimension must contain the latent and RoPE dimensions");
static_assert(PACKED_KV_ROW_BYTES == ATTENTION_OUTPUT_DIM + ROPE_DIM * QUERY_ELEMENT_BYTES +
    ATTENTION_OUTPUT_DIM / C8_QUANT_GROUP_SIZE * SCALE_ELEMENT_BYTES,
    "packed C8 rows must contain latent, RoPE and scale payloads");
static_assert(ALIGNED_KV_ROW_BYTES >= PACKED_KV_ROW_BYTES,
    "aligned KV rows must contain the packed C8 payload");
static_assert(ALIGNED_KV_ROW_BYTES % DATA_BLOCK_BYTES == 0,
    "aligned KV rows must contain complete data blocks");
static_assert(FUSED_MISS_CAPACITY <= TOPK_CAPACITY,
    "fused misses must fit one TopK row");

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE uint64_t AttentionWorkspaceBytes(uint32_t usedCoreCount)
{
    return static_cast<uint64_t>(usedCoreCount) * ATTENTION_PIPELINE_STAGE_COUNT *
        A5_S2_TILE * QUERY_DIM * QUERY_ELEMENT_BYTES;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE uint64_t MissPrefetchRowBytes()
{
    return static_cast<uint64_t>(FUSED_MISS_CAPACITY) * ALIGNED_KV_ROW_BYTES;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE uint64_t MissPrefetchRowOffset(uint32_t queryIndex)
{
    return static_cast<uint64_t>(queryIndex) * MissPrefetchRowBytes();
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE uint64_t UserWorkspaceBytes(uint32_t usedCoreCount, uint32_t queryCount)
{
    return AttentionWorkspaceBytes(usedCoreCount) +
        static_cast<uint64_t>(queryCount) * MissPrefetchRowBytes();
}

// Arch22 vector-template GM layout (one complete query per MIX core).
constexpr uint32_t ARCH22_S2_TILE = 512;
HISPARSE_COPY_SFA_C8_CONTRACT_INLINE uint32_t Arch22MatmulRows(uint32_t heads)
{
    return (heads + 15U) / 16U * 16U;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE uint64_t Arch22WorkspaceBytes(uint32_t cores, uint32_t heads)
{
    // A single return also supports msopgen's C++11 host registration pass.
    return cores * (2ULL * Arch22MatmulRows(heads) *
        (ARCH22_S2_TILE * (sizeof(float) + QUERY_ELEMENT_BYTES) + QUERY_DIM * 2 * sizeof(float)) +
        4ULL * ARCH22_S2_TILE * QUERY_DIM * QUERY_ELEMENT_BYTES + 4ULL * 2 * 128 * sizeof(int32_t));
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE bool IsSupportedHeadCount(uint32_t heads)
{
    return heads >= MIN_QUERY_HEAD_COUNT && heads <= MAX_QUERY_HEAD_COUNT &&
        (heads & (heads - 1)) == 0;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE bool IsValidQuerySegment(
    int32_t previous, int32_t end, int32_t total)
{
    return end > previous && end <= total &&
        end - previous <= static_cast<int32_t>(MAX_QUERY_COUNT);
}

// In a mixed launch only first-fill requests use the pre-copy phase.
HISPARSE_COPY_SFA_C8_CONTRACT_INLINE bool UsesCopyList(bool copyAll, int32_t firstFill)
{
    return copyAll || firstFill == 1;
}

HISPARSE_COPY_SFA_C8_CONTRACT_INLINE int64_t PackedRowOffset(
    int32_t block, uint32_t blocks, uint64_t pageStride, uint32_t rowInPage, bool allowBlockZero)
{
    return block < 0 || (!allowBlockZero && block == NULL_BLOCK_ID) ||
        static_cast<uint32_t>(block) >= blocks ? -1 :
        static_cast<int64_t>(block * pageStride + rowInPage * PACKED_KV_ROW_BYTES);
}
} // namespace hisparse_detail

#undef HISPARSE_COPY_SFA_C8_CONTRACT_INLINE

#endif
