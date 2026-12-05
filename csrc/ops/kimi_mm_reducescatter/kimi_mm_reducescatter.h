// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

static constexpr uint32_t kKimiLocalInputSize = 1536;
static constexpr uint32_t kKimiHiddenSize = 7168;
static constexpr uint32_t kKimiMaxRankCount = 8;
static constexpr uint32_t kKimiFullInputSize = kKimiMaxRankCount * kKimiLocalInputSize;
static constexpr uint32_t kKimiTileRowsPerRank = 96;
static constexpr uint32_t kKimiTileRows = kKimiMaxRankCount * kKimiTileRowsPerRank;
static constexpr uint32_t kKimiPipelineRowsPerRank = 144;
static constexpr uint32_t kKimiPipelinePanels = 2;
static constexpr uint32_t kKimiPipelinePanelWidth = kKimiHiddenSize / kKimiPipelinePanels;
static constexpr uint32_t kKimiPipelinePanelRowsPerRank = kKimiPipelineRowsPerRank * kKimiPipelinePanels;
static constexpr uint32_t kKimiCubeCores = 32;
static constexpr uint32_t kKimiVectorCores = 64;
static constexpr uint32_t kKimiSlotCount = 2;
static constexpr uint64_t kKimiSlotBytes = 16ULL * 1024 * 1024;
static constexpr uint64_t kKimiFlagRegionBytes = 8192ULL;

struct alignas(64) KimiMMReduceScatterComm {
    uint64_t peerPtrs[kKimiMaxRankCount];
    uint32_t slotSeq[kKimiSlotCount];
};

enum class KimiMixRoute : uint32_t { Pipe2 = 1, FullDirectUb = 3 };
enum class KimiCubePolicy : uint32_t {
    Compact = 4,
    SkewDeepRows = 5,
};

extern "C" bool kimi_mm_reducescatter_has_required_cores();
extern "C" int launch_kimi_mm_reducescatter(
    void* stream, void* input, void* weight, void* symmetricData, void* meta, void* output,
    uint64_t m, uint64_t outputRows, uint32_t rank, uint32_t rankCount, uint32_t inputSize,
    uint64_t slotBytes, uint64_t readyOff, uint64_t doneOff,
    KimiMixRoute route, KimiCubePolicy policy, uint32_t leftWidth);
