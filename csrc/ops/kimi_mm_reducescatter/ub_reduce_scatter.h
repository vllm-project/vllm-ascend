// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

static constexpr uint32_t UB_RS_MAX_RANKS = 8;
static constexpr uint32_t UB_RS_NUM_SLOTS = 2;
static constexpr uint64_t UB_RS_DEFAULT_SLOT_BYTES = 32ULL * 1024ULL * 1024ULL;
static constexpr uint64_t UB_RS_FLAG_REGION_BYTES = 8192ULL;

struct alignas(64) UbRsCommMeta {
    uint64_t peerPtrs[UB_RS_MAX_RANKS];
    uint32_t stepSeq;
    uint32_t slotSeq[4];
    uint32_t pad[11];
};

extern "C" int launch_ub_reduce_scatter(
    void* stream,
    uint32_t block_dim,
    void* input,
    void* meta,
    void* output,
    uint32_t m_shard,
    uint32_t n_chunk,
    uint32_t out_row_stride,
    uint32_t out_col_off,
    uint32_t rank,
    uint32_t world_size,
    int32_t fixed_slot,
    uint64_t slot_data_bytes,
    uint64_t ready_flag_off,
    uint64_t done_flag_off);
