// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace sfa_dcp {
constexpr uint32_t kPage = 128;
constexpr uint32_t kTile = 2048;
constexpr uint32_t kMaxCols = 6144;
constexpr uint32_t kMaxTopK = 4096;
constexpr uint32_t kMain = 512;
constexpr uint32_t kRope = 64;
constexpr uint32_t kWidth = kMain + kRope;
}  // namespace sfa_dcp

extern "C" {
void launch_sfa_dcp_mark(void* stream, void* tokens, void* requests, void* visible, void* table, void* scratch,
                         uint32_t rows, uint32_t width, uint32_t pitch, uint32_t requestCount, uint32_t cols,
                         uint64_t tablePitch, uint32_t pages, uint32_t aiv);
void launch_sfa_dcp_count_and_scan_by_owner(void* stream, void* mask, void* tileEnds, void* ownerTotals,
                                            uint32_t rows, uint32_t tiles, uint32_t owners, uint32_t aiv);
void launch_sfa_dcp_slots_by_owner(void* stream, void* mask, void* tileEnds, void* pages, void* local, void* dest,
                                   uint32_t rows, uint32_t rank, uint32_t capacity, uint32_t wide,
                                   uint32_t owners, uint32_t aiv);
void launch_sfa_dcp_pack(void* stream, void* main, void* rope, void* slots, void* wire, uint64_t mainPitch,
                         uint64_t ropePitch, uint64_t rows, uint32_t pageShift, uint32_t live,
                         uint32_t capacity, uint32_t aiv);
void launch_sfa_dcp_scatter_by_owner(void* stream, void* wire, void* slots, void* main, void* rope,
                                     uint32_t capacity, uint32_t rows, uint32_t owners, uint32_t aiv);
}
