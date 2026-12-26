#pragma once

#include <cstdint>

constexpr uint64_t kHcommScatterMaxLanes = 4;
constexpr uint64_t kHcommTokenSourceSwapped = 0;
constexpr uint64_t kHcommTokenSourceSynthetic = 1;
constexpr uint64_t kHcommTokenSourceSdma = 2;
// 30 decode steps x 78 layers x 2 IO groups = 4680 records.  Keep enough
// local HBM history to profile a full-size model without overwriting warmup.
constexpr uint64_t kHcommProfileSlots = 8192;

enum class HcommKvcacheProfileKind : uint64_t {
    SCATTER_COPY = 1,
    BANDWIDTH_PROBE = 2,
};

struct alignas(64) HcommKvcacheProfileRecord {
    uint64_t committedGeneration;
    uint64_t kind;
    uint64_t mode;
    uint64_t logicalBytes;
    uint64_t transferBytes;
    uint64_t entries;
    uint64_t lanes;
    uint64_t readyWaitNs;
    uint64_t prepareNs;
    uint64_t submitNs;
    uint64_t synchronizeNs;
    uint64_t completionWaitNs;
    uint64_t localScatterNs;
    uint64_t totalNs;
    uint64_t pullEntries;
    uint64_t pushEntries;
};
static_assert(sizeof(HcommKvcacheProfileRecord) == 128);

// The ACL CCL-kernel loader invokes an AICPU entry with one contiguous
// argument block. Keep this layout shared by the host launcher and entry.
struct HcommKvcacheScatterCopyArgs {
    void* hbmKpe;
    void* hbmCkv;
    void* hbmStaging;
    const int32_t* hbmBlockTable;
    const uint64_t* dramBlockTable;
    const int32_t* srcTokenIds;
    const int32_t* dstSlots;
    const int32_t* copyCounts;
    int32_t* readyFlag;
    uint64_t thread;
    uint64_t channel;
    uint64_t hbmBlockCount;
    uint64_t hbmStagingBlocks;
    uint64_t hbmMaxBlocks;
    uint64_t dramMaxBlocks;
    uint64_t batchSize;
    uint64_t laneCount;
    uint64_t laneThreads[kHcommScatterMaxLanes];
    uint64_t laneChannels[kHcommScatterMaxLanes];
    uint64_t stagingGva;
    uint64_t commandGva;
    void* deviceControl;
    uint64_t generation;
    uint64_t hostPushPercent;
    uint64_t commandSlots;
    uint64_t localOnly;
    HcommKvcacheProfileRecord* profileRing;
    uint64_t profileSlots;
    // Experimental arguments are appended to preserve the existing ABI prefix.
    uint64_t hostTokenGather;
    uint64_t scatterAfterGather;
    uint64_t deferCompletionToAttention;
    uint64_t ioBytes;
    // Graph replay从固定地址读取每轮generation，并用versioned ready避免
    // 把上一轮完成状态误认为当前轮。
    const uint64_t* readyGeneration;
    const uint64_t* generationTensor;
    uint64_t* orderingTicket;
    // 仅影响 Graph token-gather 组包；synthetic 是不校验数据的性能 AB。
    uint64_t tokenSourceMode;
    uint64_t syntheticCopyCount;
};

struct HcommRawScatterRuntimeContext {
    void* hbmStaging;
    uint64_t hbmStagingBlocks;
    uint64_t stagingGva;
    uint64_t commandGva;
    void* deviceControl;
    uint64_t generation;
    uint64_t hostPushPercent;
    uint64_t commandSlots;
    uint64_t laneCount;
    uint64_t laneThreads[kHcommScatterMaxLanes];
    uint64_t laneChannels[kHcommScatterMaxLanes];
    HcommKvcacheProfileRecord* profileRing;
    uint64_t profileSlots;
    uint64_t hostTokenGather;
    uint64_t scatterAfterGather;
    uint64_t deferCompletionToAttention;
    uint64_t ioBytes;
};

enum class HcommKvcacheBandwidthMode : uint64_t {
    PULL_CONTIGUOUS = 0,
    PUSH_CONTIGUOUS = 1,
    PUSH_AGGREGATE = 2,
};

struct HcommKvcacheBandwidthArgs {
    void* hbmStaging;
    const uint64_t* remoteGvas;
    uint64_t remoteGvaCount;
    uint64_t transferBytes;
    uint64_t mode;
    uint64_t hbmStagingBytes;
    uint64_t laneCount;
    uint64_t laneThreads[kHcommScatterMaxLanes];
    uint64_t laneChannels[kHcommScatterMaxLanes];
    uint64_t stagingGva;
    uint64_t commandGva;
    void* deviceControl;
    uint64_t generation;
    uint64_t commandSlots;
    uint64_t segments;
    HcommKvcacheProfileRecord* profileRing;
    uint64_t profileSlots;
};
