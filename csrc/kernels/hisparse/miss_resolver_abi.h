// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#pragma once

#include <cstdint>

namespace hisparse_device {

inline constexpr int32_t kTile = 128;
inline constexpr int32_t kPlanSuffix = 8;
inline constexpr int32_t kPlanGroup = 32;
inline constexpr int32_t kMaxTopK = 2048;
inline constexpr int32_t kMaxHot = 10240;
inline constexpr int32_t kMissLimit = 1024;
inline constexpr int32_t kHashSize = 2 * kMissLimit;
inline constexpr int32_t kGroupWords = 8;
inline constexpr int32_t kStatusWords = 8;

enum GroupWord : int32_t { First, QueryRows, State, Owner, Request, Eligible };
enum Status : int32_t { Complete = 0, Unsupported = 1, InvalidPositions = 2, MissOverflow = 3,
                        InvalidPacket = 4, InvalidState = 5, InvalidDestination = 6 };

// All pointer and shape lanes are uint64 on the little-endian host and AIV.
// The caller retains the pointed-to tensors for the lifetime of the captured graph.
enum Operand : int32_t {
    Groups, Attention, HitSlots, MissCount, BadCount, MissHost, MissCol, Plan, Tags, Lru, Reverse, HotTable, Result,
    Rows, TopK, GroupCount, StateRows, OwnerRows, Hot, BankWidth, RequestRows, TableWidth, TableStride,
    HotBlock, AttentionStride, AttentionCapacity, MaxUnion, TagStride, LruStride, PlanStride,
    DescriptorWords
};

} // namespace hisparse_device
