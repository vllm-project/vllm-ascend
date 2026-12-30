// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

namespace vllm_ascend {
struct KdaTokenPartition {
    int64_t chunksPerRank;
    int64_t tokensPerChunk;
    uint32_t blocks;
};

inline KdaTokenPartition partitionKdaTokens(int64_t capacity, int64_t ranks, int64_t aivCores) {
    const int64_t targetChunks = std::min(capacity, std::max<int64_t>(1, aivCores / ranks));
    const int64_t tokensPerChunk = 1 + (capacity - 1) / targetChunks;
    const int64_t chunks = 1 + (capacity - 1) / tokensPerChunk;
    return {chunks, tokensPerChunk, static_cast<uint32_t>(std::min(aivCores, ranks * chunks))};
}

inline bool isKdaBs12Layout(int64_t ranks, int64_t capacity, int64_t heads, const KdaTokenPartition& partition) {
    return ranks == 8 && capacity == 48 && heads == 12 && partition.chunksPerRank == 8 &&
           partition.tokensPerChunk == 6 && partition.blocks == 64;
}
}  // namespace vllm_ascend
