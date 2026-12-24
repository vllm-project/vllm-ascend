// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_UB_H
#define VLLM_HISPARSE_QLIH_QLI_V2_UB_H

#include "qli_v2_contract.h"

namespace qlih {

constexpr int64_t PARTIAL_TOPK_PARTS_PER_ITERATION = 11;
constexpr int64_t PARTIAL_TOPK_MERGE_ELEMENTS = TOPK * 12;
// Once the score stores have completed, only the next QK result can
// still be live below this area (64 KiB). Cover a 32K shard plus a tail.
constexpr int64_t SINGLE_PASS_TOKENS = 33024;

constexpr uint64_t LD_SCORES_OFFSET = 0;
constexpr uint64_t LD_SCORES_BYTES = PARTIAL_TOPK_MERGE_ELEMENTS * sizeof(uint16_t);
constexpr uint64_t LD_PAYLOAD_OFFSET = LD_SCORES_OFFSET + LD_SCORES_BYTES;
constexpr uint64_t LD_PAYLOAD_BYTES = PARTIAL_TOPK_MERGE_ELEMENTS * sizeof(uint32_t);
constexpr uint64_t LD_TMP_OFFSET = LD_PAYLOAD_OFFSET + LD_PAYLOAD_BYTES;
constexpr uint64_t LD_TMP_BYTES = PARTIAL_TOPK_MERGE_ELEMENTS * sizeof(uint16_t);
constexpr uint64_t LD_SELECTED_SCORES_OFFSET = LD_TMP_OFFSET + LD_TMP_BYTES;
constexpr uint64_t LD_SELECTED_SCORES_BYTES = TOPK * sizeof(uint16_t);
constexpr uint64_t LD_SELECTED_PAYLOAD_OFFSET =
    LD_SELECTED_SCORES_OFFSET + LD_SELECTED_SCORES_BYTES;
constexpr uint64_t LD_SELECTED_PAYLOAD_BYTES = TOPK * sizeof(uint32_t);
constexpr uint64_t LD_HIST_OFFSET = LD_SELECTED_PAYLOAD_OFFSET + LD_SELECTED_PAYLOAD_BYTES;
constexpr uint64_t LD_HISTOGRAM_BYTES = VECTOR_BYTES * sizeof(uint32_t);
constexpr uint64_t LD_HIGH_OFFSET = LD_HIST_OFFSET + LD_HISTOGRAM_BYTES;
constexpr uint64_t LD_LOW_OFFSET = LD_HIGH_OFFSET + LD_HISTOGRAM_BYTES;
constexpr uint64_t LD_KTH_OFFSET = LD_LOW_OFFSET + LD_HISTOGRAM_BYTES;
constexpr uint64_t LD_KTH_BYTES = VECTOR_U32_LANES * sizeof(uint32_t);
constexpr uint64_t LD_STAGE_BYTES = LD_KTH_OFFSET + LD_KTH_BYTES;

constexpr uint64_t SINGLE_PASS_UB_START = 72U * 1024U;
// During scoring the forward map occupies the top of UB, beyond the
// score output ring. During selection the map and both scratch arrays
// must coexist. 17K covers a 16K shard and the final causal pages.
constexpr uint32_t PACKED_TILE_TOKENS = 17U * 1024U;
constexpr uint64_t SLOT_MAP = UB_BYTES - PACKED_TILE_TOKENS * sizeof(uint32_t);

template<bool Packed>
struct SinglePassLayout {
    static constexpr uint64_t TOKENS = Packed ? PACKED_TILE_TOKENS : SINGLE_PASS_TOKENS;
    static constexpr uint64_t SCORES = SINGLE_PASS_UB_START;
    static constexpr uint64_t TMP = SCORES + TOKENS * sizeof(uint16_t);
    static constexpr uint64_t HIST = TMP + TOKENS * sizeof(uint16_t);
    static constexpr uint64_t HIGH = HIST + LD_HISTOGRAM_BYTES;
    static constexpr uint64_t LOW = HIGH + LD_HISTOGRAM_BYTES;
    static constexpr uint64_t KTH = LOW + LD_HISTOGRAM_BYTES;
    static constexpr uint64_t VALUES = KTH + LD_KTH_BYTES;
    static constexpr uint64_t END = VALUES + TOPK * sizeof(uint16_t);
};

static_assert(LD_STAGE_BYTES <= UB_BYTES);
static_assert(PACKED_TILE_TOKENS % VECTOR_BYTES == 0);
static_assert(SinglePassLayout<true>::END <= SLOT_MAP);
static_assert(SinglePassLayout<false>::END <= UB_BYTES);
} // namespace qlih
#endif
