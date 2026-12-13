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
static constexpr uint64_t kKimiFlagHalfBytes = 4096ULL;
static constexpr uint64_t kKimiFlagRegionBytes = 8192ULL;

constexpr uint64_t KimiSlotBytes(uint64_t rankCount)
{
    return kKimiSlotBytes * rankCount / kKimiMaxRankCount;
}

struct alignas(64) KimiMMReduceScatterComm {
    uint64_t peerPtrs[kKimiMaxRankCount];
    uint32_t slotSeq[kKimiSlotCount];
};

enum class KimiMixRoute : uint32_t { Pipe2 = 1, FullDirectUb = 3 };
enum class KimiCubePolicy : uint32_t {
    Compact = 4,
    SkewDeepRows = 5,
};

struct KimiMmReducescatterTilingData {
    uint64_t m;
    uint64_t outputRows;
    uint64_t slotBytes;
    uint64_t readyOff;
    uint64_t doneOff;
    uint32_t rank;
    uint32_t rankCount;
    uint32_t inputSize;
    uint32_t route;
    uint32_t policy;
    uint32_t leftWidth;
};
