// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

static constexpr uint32_t kKimiLocalInputSize = 1536;
static constexpr uint32_t kKimiHiddenSize = 7168;

static constexpr uint32_t kKimiRankCount = 8;
static constexpr uint32_t kKimiSlotCount = 2;
static constexpr uint64_t kKimiFlagRegionBytes = 8192ULL;

struct alignas(64) KimiMMReduceScatterComm {
    uint64_t peerPtrs[kKimiRankCount];
    uint32_t slotSeq[kKimiSlotCount];
};

enum class KimiMixRoute : uint32_t { Pipe2 = 1, FullDirectUb = 3 };
enum class KimiCubePolicy : uint32_t {
    Compact = 4,
    SkewDeepRows = 5,
    LargeBothDeep = 14,
    LargeL1Resident = 17,
};

extern "C" uint32_t kimi_mm_reducescatter_core_pairs();
extern "C" int launch_kimi_mm_reducescatter(
    void* stream, void* input, void* weight, void* symmetricData, void* meta, void* output,
    uint32_t corePairs, uint32_t m, uint32_t outputRows, uint32_t rank, uint64_t slotBytes, uint64_t readyOff, uint64_t doneOff,
    KimiMixRoute route, KimiCubePolicy policy, uint32_t leftWidth);
