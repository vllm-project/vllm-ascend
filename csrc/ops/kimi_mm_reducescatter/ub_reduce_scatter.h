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

enum class KimiMixRoute : uint32_t { Pipe2 = 1, FullDirectUb = 3 };
enum class KimiCubePolicy : uint32_t {
    Original = 0, WideTile = 1, Balanced = 2, ResidentWeight = 3, Compact = 4,
    SkewDeepRows = 5, SkewResidentWeight = 6, FullDeepRows = 7,
    M512ResidentDeep = 8, M512ThreeLeft = 9, M512ThreeLeftResidentRight = 10, M512DeferredDone = 11,
    LargeLeftDeep = 12, LargeRightDeep = 13, LargeBothDeep = 14,
    LargeL1Resident = 17,
};

extern "C" uint32_t kimi_mix_core_pairs();
extern "C" int launch_kimi_single_mix(
    void* stream, void* input, void* weight, void* symmetricData, void* meta, void* output,
    uint32_t corePairs, uint32_t m, uint32_t outputRows, uint32_t rank, uint64_t slotBytes, uint64_t readyOff, uint64_t doneOff,
    KimiMixRoute route, KimiCubePolicy policy, uint32_t leftWidth);
