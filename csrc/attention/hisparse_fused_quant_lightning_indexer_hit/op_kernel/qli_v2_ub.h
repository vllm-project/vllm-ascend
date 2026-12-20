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
constexpr uint64_t SINGLE_PASS_SCORES_OFFSET = SINGLE_PASS_UB_START;
constexpr uint64_t SINGLE_PASS_SCORE_BYTES = SINGLE_PASS_TOKENS * sizeof(uint16_t);
constexpr uint64_t SINGLE_PASS_TMP_OFFSET = SINGLE_PASS_SCORES_OFFSET + SINGLE_PASS_SCORE_BYTES;
constexpr uint64_t SINGLE_PASS_HIST_OFFSET = SINGLE_PASS_TMP_OFFSET + SINGLE_PASS_SCORE_BYTES;
constexpr uint64_t SINGLE_PASS_HIGH_OFFSET = SINGLE_PASS_HIST_OFFSET + LD_HISTOGRAM_BYTES;
constexpr uint64_t SINGLE_PASS_LOW_OFFSET = SINGLE_PASS_HIGH_OFFSET + LD_HISTOGRAM_BYTES;
constexpr uint64_t SINGLE_PASS_KTH_OFFSET = SINGLE_PASS_LOW_OFFSET + LD_HISTOGRAM_BYTES;
constexpr uint64_t SINGLE_PASS_VALUES_OFFSET = SINGLE_PASS_KTH_OFFSET + LD_KTH_BYTES;
constexpr uint64_t SINGLE_PASS_VALUES_BYTES = TOPK * sizeof(uint16_t);
constexpr uint64_t SINGLE_PASS_END = SINGLE_PASS_VALUES_OFFSET + SINGLE_PASS_VALUES_BYTES;

static_assert(LD_STAGE_BYTES <= UB_BYTES);
static_assert(SINGLE_PASS_END <= UB_BYTES);
} // namespace qlih
#endif
