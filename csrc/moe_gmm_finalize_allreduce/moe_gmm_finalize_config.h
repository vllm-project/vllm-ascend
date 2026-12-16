#ifndef MOE_GMM_FINALIZE_CONFIG_H
#define MOE_GMM_FINALIZE_CONFIG_H
#include <stdint.h>
namespace MoeGmmFinalize {
constexpr uint32_t kHidden = 6144U;
constexpr uint32_t kKTp = 128U;
constexpr uint32_t kExpertNum = 256U;
constexpr uint32_t kTopK = 8U;
constexpr uint32_t kOwners = 24U;
constexpr uint32_t kBlockDim = 48U;
constexpr uint32_t kBaseM = 16U;
constexpr uint32_t kBaseN = 32U;
constexpr uint32_t kBaseK = 32U;
// One immutable zero template followed by 24 independent raw ping-pong slots.
// Mutable epoch, FP32 routed-scale bits, TP rank.
constexpr uint64_t kConfigWords = 3ULL;
constexpr uint64_t kWorkspaceWords = 30976ULL;
constexpr uint64_t kInputStageOffset = 0ULL;
constexpr uint32_t kZeroBytes = kBaseM * kKTp;
constexpr uint64_t kZeroWords = kZeroBytes / sizeof(int64_t);
// Preserve the qualified Fixpipe row pitch; only valid M=1 is stored.
constexpr uint32_t kFixpipeStride = 320U;
constexpr uint32_t kPayloadElems = 1280U;
constexpr uint64_t kRingWordsPerGroup = kPayloadElems;
constexpr uint64_t kMmOffset = kZeroWords;
constexpr uint64_t kArenaBytes = 110592ULL;
constexpr uint32_t kA1Bytes = kZeroBytes;
constexpr uint32_t kB1Bytes = kKTp * 128U;
constexpr uint32_t kL0ABytes = 2U * kBaseM * kBaseK;
constexpr uint32_t kL0BBytes = 2U * kBaseK * 128U;
constexpr uint32_t kL0CBytes = kBaseM * 128U * sizeof(int32_t);
constexpr uint32_t kL0Slots = 2U;
constexpr uint32_t kL0AElems = kBaseM * kBaseK;
constexpr uint32_t kL0BElems = kBaseK * 128U;
constexpr uint32_t kFixEventBase = 3U;
constexpr uint32_t kAEventBase = 3U;
constexpr uint32_t kBEventBase = 5U;
constexpr uint32_t kA1Event = 4U;
constexpr uint32_t kB1EventBase = 6U;
static_assert(kMmOffset == 256ULL, "raw workspace offset");
static_assert(kMmOffset + kOwners * kRingWordsPerGroup == kWorkspaceWords,
              "raw slots must fit the workspace");
}  // namespace MoeGmmFinalize
#endif
