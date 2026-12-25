// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace ling_csa {
constexpr uint32_t HEADS = 32;
constexpr uint32_t DIM = 128;
constexpr uint32_t RATIO = 4;
constexpr uint32_t KEEP = 512;
constexpr uint32_t BUDGET = KEEP * RATIO;
constexpr uint32_t TOKENS = BUDGET + RATIO - 1;
constexpr uint32_t MAX_GROUPS = 1U << 18;
constexpr uint32_t DOTS_PER_TILE = HEADS * KEEP;
constexpr uint32_t PAIRS_PER_TILE = 2 * KEEP;

// Bound graph scratch even for a 32-request verification batch.
constexpr uint32_t WAVE = 2;
constexpr uint32_t QUERY_TILE = 3;  // Two passes over six verification rows.
void QueryKey(void* stream, void* q, void* cache, void* blocks, void* lengths, void* scratch, uint32_t width,
              uint32_t pages, uint32_t pageSize, uint64_t pageStride, uint32_t capacity, uint32_t batch,
              uint32_t tableStride);
void Decode(void* stream, void* query, void* weights, void* cache, void* table, void* visible,
            void* scratch, void* output, uint32_t requests, uint32_t width, uint32_t pages,
            uint32_t pageSize, uint64_t pageStride, uint32_t tableStride, uint32_t capacity);
void Pack(void* stream, void* groups, void* positions, void* output, uint32_t rows, bool grouped);
constexpr uint32_t REPAIR_CORES = 24;
constexpr uint32_t REPAIR_BUFFERS = 2;
constexpr uint32_t MLA_PAGE = 128;
constexpr uint32_t MLA_KEY = 512;
constexpr uint32_t MLA_ROPE = 64;
constexpr uint32_t GATHER_PAGES = (TOKENS + MLA_PAGE - 1) / MLA_PAGE;
void Select(void* stream, void* q, void* weights, void* cache, void* table, void* positions,
            void* ids, void* values, void* length, void* flags, void* out, void* scratch, uint32_t rows,
            uint32_t pages, uint32_t pageSize, uint64_t stride, uint32_t columns);
void Repair(void* stream, void* q, void* weights, void* cache, void* table, void* positions, void* flags,
            void* keys, void* scratch, uint32_t rows, uint32_t pages, uint32_t pageSize, uint64_t stride,
            uint32_t columns);
void GatherKv(void* stream, void* key, void* rope, void* slots, void* outK, void* outR, uint32_t rows,
              uint32_t pages, uint64_t kStride, uint64_t rStride);
}  // namespace ling_csa
