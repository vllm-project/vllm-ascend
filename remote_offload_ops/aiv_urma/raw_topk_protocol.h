// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../hcomm_kernel/raw_ub_hybrid_protocol.h"

namespace topk_probe {
constexpr uint32_t kCapability = 1;
constexpr uint32_t kMode = 3;
constexpr uint32_t kWireUrmaRm = 1; // URMA_TM_RM；不是资源封装的 0=RM
constexpr uint32_t kQueries = 4;
constexpr uint32_t kTopk = 2048;
constexpr uint32_t kMaxBatch = 16;
constexpr uint64_t kPayloadCapacity = kMaxBatch * kQueries * kTopk * 4ULL;
constexpr uint64_t kReplyStride = 64 + kPayloadCapacity;
constexpr uint64_t kScratchOffset = 64 + kPayloadCapacity;

inline bool ValidPoolPeer(const RawUbPeerDescriptor& peer)
{
    return peer.magic == kRawUbPeerMagic && peer.version == kRawUbPeerVersion &&
        peer.transportMode == kWireUrmaRm && peer.segmentBytes > 0 &&
        peer.segmentBytes <= sizeof(peer.segment);
}

struct alignas(64) Request {
    uint64_t generation;
    uint32_t payloadBytes;
    uint32_t mode;
    uint64_t stepId;
    uint32_t layerId;
    uint32_t requestBase;
    uint32_t batchSize;
    uint32_t queryCount;
    uint32_t topk;
    uint32_t seqLen;
    uint64_t patternSeed;
    uint64_t reserved;
};

enum Status : uint32_t { OK, BAD_HEADER, OUT_OF_RANGE, NOT_SORTED, PATTERN_MISMATCH };
struct alignas(64) Response {
    uint64_t generation;
    uint32_t status;
    uint32_t echoedBytes;
    uint64_t firstBadIndex;
    int32_t actual;
    int32_t expected;
    uint64_t validateNs;
    uint64_t reserved[3];
};
static_assert(sizeof(Request) == 64 && sizeof(Response) == 64);
static_assert(offsetof(Request, mode) == 12);
static_assert(offsetof(Request, patternSeed) == 48);
static_assert(offsetof(Response, validateNs) == 32);
static_assert(kScratchOffset + sizeof(Response) < kRawUbCommandCommitOffset / 64 * 64);

inline bool ValidHeader(const Request& h, uint64_t generation, uint32_t slot)
{
    return generation != 0 && h.generation == generation &&
        (generation - 1) % kRawUbCommandSlots == slot && h.mode == kMode &&
        h.batchSize >= 1 && h.batchSize <= kMaxBatch &&
        h.queryCount == kQueries && h.topk == kTopk &&
        h.seqLen >= 4096 && h.seqLen <= INT32_MAX && h.reserved == 0 &&
        h.payloadBytes == h.batchSize * kQueries * kTopk * sizeof(int32_t);
}

inline int32_t Pattern(const Request& h, uint32_t b, uint32_t q, uint32_t k)
{
    const uint64_t base = (h.patternSeed + 17ULL * (uint64_t(h.requestBase) + b) +
        131ULL * q) % (h.seqLen - 4096ULL + 1);
    return static_cast<int32_t>(base + 2 * k);
}

// 无动态分配；header 非法时不解引用 payload。每类错误取第一个展平位置。
inline Response Validate(const Request& h, const int32_t* tokens,
    uint64_t generation, uint32_t slot, bool checkTokens)
{
    Response r{};
    r.generation = generation;
    r.firstBadIndex = UINT64_MAX;
    if (!ValidHeader(h, generation, slot)) {
        r.status = BAD_HEADER;
        return r;
    }
    r.echoedBytes = h.payloadBytes;
    if (!checkTokens) return r;
    const uint32_t count = h.payloadBytes / sizeof(int32_t);
    // 先检查范围与排序，再比 pattern，避免乱序被分类成 pattern 错误。
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t token = tokens[i];
        if (token < 0 || uint32_t(token) >= h.seqLen) {
            r.status = OUT_OF_RANGE;
        } else if (i % kTopk && token <= tokens[i - 1]) {
            r.status = NOT_SORTED;
            r.expected = tokens[i - 1] + 1;
        }
        if (r.status) {
            r.firstBadIndex = i;
            r.actual = token;
            return r;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t expected = Pattern(h, i / (kQueries * kTopk),
            i / kTopk % kQueries, i % kTopk);
        if (tokens[i] != expected) {
            r.status = PATTERN_MISMATCH;
            r.firstBadIndex = i;
            r.actual = tokens[i];
            r.expected = expected;
            break;
        }
    }
    return r;
}
}  // namespace topk_probe
