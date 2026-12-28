// SPDX-License-Identifier: Apache-2.0
#define DS_PREFETCH 1
#define DS_FINE_PHASE 1
// Correctness expansion only. Reuses the validated serial tile protocol.
// Each task owns four query rows and four GQA heads; higher GQA uses head tiles.
// Raw Q is loaded directly; caller supplies physical unions and per-query masks.
#include "union_bf16_attention_vector.hpp"

extern "C" __global__ __mix__(1, 2) void qwen4_union_bf16_attention_nopack_wide(
    GM_ADDR query, GM_ADDR cache, GM_ADDR groups, GM_ADDR rawMasks, GM_ADDR tokenMasks, GM_ADDR counts,
    GM_ADDR scores, GM_ADDR probability, GM_ADDR contribution, GM_ADDR output,
    uint32_t taskCount, uint32_t coreCount, uint32_t kvHeads, uint32_t headTiles,
    uint32_t numRows, uint32_t queryHeads,
    uint64_t pageStride, uint64_t fftsBase, uint64_t queryRowStride, uint64_t queryHeadStride) {
    AscendC::SetSyncBaseAddr(fftsBase);
    // AscendC GetBlockIdx returns physical AIV index, unlike the Cube index.
    // This kernel's declared task ratio is exactly two AIVs per Cube.
    const uint32_t core = g_coreType == AscendC::AIV ? AscendC::GetBlockIdx() / 2 : AscendC::GetBlockIdx();
    for (uint32_t task = core; task < taskCount; task += coreCount) {
        const uint32_t kvHead = (task / headTiles) % kvHeads;
        const uint32_t batch = task / (headTiles * kvHeads);
        auto taskQuery = query;
        auto headCache = cache + uint64_t(kvHead) * 2 * 128 * 256 * sizeof(UnionA3NoPackWideBase::BF16);
        auto batchGroups = groups + uint64_t(batch) * 4096 * sizeof(int32_t);
        auto batchMasks = rawMasks + uint64_t(batch) * 4096 * sizeof(int32_t);
        auto batchDescriptors = tokenMasks + uint64_t(batch) * 4096 * sizeof(uint64_t); // private ABI slot
        auto batchCount = counts + uint64_t(batch) * sizeof(int32_t);
        auto coreScores = scores + uint64_t(core) * 3 * 16 * 128 * sizeof(float);
        auto coreProbability = probability + uint64_t(core) * 3 * 16 * 128 * sizeof(UnionA3NoPackWideBase::BF16);
        auto coreContribution = contribution + uint64_t(core) * 3 * 16 * 256 * sizeof(float);
        auto taskOutput = output + uint64_t(task) * 16 * 256 * sizeof(UnionA3NoPackWideBase::BF16);
        if constexpr (g_coreType == AscendC::AIC) {
            UnionA3NoPackWideBase::cube(taskQuery, headCache, batchDescriptors, batchMasks, batchCount,
                coreScores, coreProbability, coreContribution, pageStride, queryRowStride, queryHeadStride,
                batch, kvHead, queryHeads / kvHeads, task % headTiles, numRows);
        }
        if constexpr (g_coreType == AscendC::AIV) {
            UnionA3NoPackWideVector::vector_direct(batchMasks, batchCount, coreScores, coreProbability,
                coreContribution, output, numRows, queryHeads, queryHeads / kvHeads,
                batch, kvHead, task % headTiles);
        }
    }
}
