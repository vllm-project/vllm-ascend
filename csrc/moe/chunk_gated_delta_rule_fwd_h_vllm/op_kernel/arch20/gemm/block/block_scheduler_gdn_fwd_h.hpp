/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "catlass/gemm_coord.hpp"
using namespace Catlass;

#ifndef CATLASS_GEMM_SCHEDULER_GDN_FWD_H_HPP
#define CATLASS_GEMM_SCHEDULER_GDN_FWD_H_HPP

// constexpr uint32_t PING_PONG_STAGES = 1;
constexpr uint32_t PING_PONG_STAGES = 2;

template <typename T>
CATLASS_DEVICE T AlignUp(T a, T b) {
    return (b == 0) ? 0 : (a + b - 1) / b * b;
}

template <typename T>
CATLASS_DEVICE T Min(T a, T b) {
    return (a > b) ? b : a;
}

template <typename T>
CATLASS_DEVICE T Max(T a, T b) {
    return (a > b) ? a : b;
}

namespace Catlass::Gemm::Block {

struct GDNFwdHOffsets {
    uint32_t slot;        // headInnerIdx: which L1-resident h bank this body's head uses
    uint64_t hSrcOffset;
    uint64_t hDstOffset;
    uint64_t uvOffset;
    uint64_t wkOffset;
    uint64_t wOffset;
    uint64_t gOffset;
    uint32_t hWorkOffset;
    uint32_t vWorkOffset;
    uint64_t initialStateOffset;
    uint64_t finalStateOffset;
    bool isInitialState;
    bool isFinalState;
    uint32_t blockTokens;
    uint32_t vTileStart;
    uint32_t vTileDim;
    bool isDummyHead;
    uint32_t batchIdx;
    uint32_t headIdx;
    uint32_t chunkIdx;

};

struct BlockSchedulerGdnFwdH {
    uint32_t batch;
    uint32_t seqlen;
    uint32_t kNumHead;
    uint32_t vNumHead;
    uint32_t kHeadDim;
    uint32_t vHeadDim;
    uint32_t chunkSize;
    uint32_t initalStateStride0;
    uint32_t vBlockSize;
    uint32_t isVariedLen;
    uint32_t shapeBatch;
    uint32_t tokenBatch;
    bool useInitialState;
    bool storeFinalState;
    uint32_t numSeqWorkspaceOffset;
    uint32_t numChunksWorkspaceOffset;

    uint32_t taskIdx;
    uint32_t taskLoops;
    uint32_t cubeCoreIdx;
    uint32_t cubeCoreNum;
    uint32_t vLoops;
    uint32_t taskNum;
    uint32_t headGroups;
    uint32_t totalChunks;
    uint32_t totalTokens;
    uint32_t headInnerLoop;

    uint32_t iterId {0};
    bool hasDummyHead;
    bool pairHeads;
    bool isRunning;
    bool processNewTask {true};
    bool firstLoop {true};
    bool lastLoop {false};
    GDNFwdHOffsets offsets[PING_PONG_STAGES];
    int32_t currStage{PING_PONG_STAGES - 1};

    uint32_t vIdx;
    uint32_t batchIdx;
    uint32_t baseHeadIdx;
    uint32_t chunkIdx;
    uint32_t headInnerIdx;
    uint32_t vHeadIdx;
    uint32_t kHeadIdx;
    uint32_t shapeBatchIdx;
    uint32_t tokenBatchIdx;
    
    uint32_t chunkOffset;
    uint32_t tokenOffset;
    uint32_t batchChunks;
    uint32_t batchTokens;

    AscendC::GlobalTensor<int64_t> gmSeqlen;
    AscendC::GlobalTensor<int64_t> gmNumSeq;
    AscendC::GlobalTensor<int64_t> gmNumChunks;

    Arch::CrossCoreFlag cube1Done{0};
    Arch::CrossCoreFlag vec1Done{1};
    Arch::CrossCoreFlag cube2Done{2};
    Arch::CrossCoreFlag vec2Done{3};

    CATLASS_DEVICE
    BlockSchedulerGdnFwdH() {}

    CATLASS_DEVICE
    void Init(GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR tiling, GM_ADDR user, uint32_t coreIdx, uint32_t coreNum) {
        __gm__ ChunkGatedDeltaRuleFwdHVllmTilingData *__restrict gdnFwdHTilingData = reinterpret_cast<__gm__ ChunkGatedDeltaRuleFwdHVllmTilingData *__restrict>(tiling);

        batch = gdnFwdHTilingData->batch;
        seqlen = gdnFwdHTilingData->seqlen;
        kNumHead = gdnFwdHTilingData->kNumHead;
        vNumHead = gdnFwdHTilingData->vNumHead;
        kHeadDim = gdnFwdHTilingData->kHeadDim;
        vHeadDim = gdnFwdHTilingData->vHeadDim;
        vBlockSize = gdnFwdHTilingData->vTileDim;
        chunkSize = gdnFwdHTilingData->chunkSize;
        // Contiguous state layout: stride equals vHeadDim (initalStateStride0 attr removed).
        initalStateStride0 = gdnFwdHTilingData->vHeadDim;
        isVariedLen = gdnFwdHTilingData->isVariedLen;
        shapeBatch = gdnFwdHTilingData->shapeBatch;
        tokenBatch = gdnFwdHTilingData->tokenBatch;
        useInitialState = gdnFwdHTilingData->useInitialState;
        storeFinalState = gdnFwdHTilingData->storeFinalState;
        numSeqWorkspaceOffset = gdnFwdHTilingData->numSeqWorkspaceOffset;
        numChunksWorkspaceOffset = gdnFwdHTilingData->numChunksWorkspaceOffset;

        gmSeqlen.SetGlobalBuffer((__gm__ int64_t *)cu_seqlens);
        gmNumSeq.SetGlobalBuffer((__gm__ int64_t *)(user + numSeqWorkspaceOffset));
        gmNumChunks.SetGlobalBuffer((__gm__ int64_t *)(user + numChunksWorkspaceOffset));

        if (isVariedLen) {
            gmNumChunks.SetValue(0, 0);
            gmNumSeq.SetValue(0, 0);
            uint32_t actualBatch = 0;
            int64_t prevSeq = 0, currSeq;
            for (uint32_t b = 1; b <= tokenBatch; b++) {
                currSeq = gmSeqlen.GetValue(b);
                int64_t batchSeqLen = currSeq - prevSeq;
                if (batchSeqLen > 0) {
                    actualBatch++;
                    gmNumSeq.SetValue(actualBatch, currSeq);
                    int64_t batchChunk = (batchSeqLen + chunkSize - 1) / chunkSize;
                    gmNumChunks.SetValue(actualBatch, gmNumChunks.GetValue(actualBatch - 1) + batchChunk);
                }
                prevSeq = currSeq;
            }
            tokenBatch = actualBatch;
            batch = actualBatch;
            totalChunks = gmNumChunks.GetValue(tokenBatch);
            totalTokens = gmNumSeq.GetValue(tokenBatch);
        } else {
            totalChunks = (seqlen + chunkSize - 1) / chunkSize;
            totalTokens = seqlen;
        }

        cubeCoreIdx = coreIdx;
        cubeCoreNum = coreNum;
        vLoops = (vHeadDim + vBlockSize - 1) / vBlockSize;
        taskNum = vLoops * batch * vNumHead;
        headGroups = vNumHead / kNumHead;
        hasDummyHead = (taskNum % (PING_PONG_STAGES * cubeCoreNum) <= cubeCoreNum) && (taskNum % (PING_PONG_STAGES * cubeCoreNum) > 0);
        taskLoops = (taskNum + cubeCoreNum * PING_PONG_STAGES - 1) / (cubeCoreNum * PING_PONG_STAGES);
        // A head pair must stay within a batch and V tile, including packed batches.
        pairHeads = (vNumHead % PING_PONG_STAGES == 0);
        headInnerLoop = pairHeads && taskNum > cubeCoreNum ? PING_PONG_STAGES : 1;
        taskIdx = cubeCoreIdx * headInnerLoop;
        isRunning = taskIdx < taskNum;

    }

    CATLASS_DEVICE
    void InitTask() {
        iterId++;
        currStage = (currStage + 1) % PING_PONG_STAGES;
        if (processNewTask) {
            if (taskIdx >= taskNum) {
                lastLoop = true;
                isRunning = false;
                return;
            }
            vIdx = taskIdx / (batch * vNumHead);
            batchIdx = (taskIdx - vIdx * batch * vNumHead) / vNumHead;
            baseHeadIdx = taskIdx % vNumHead;
            shapeBatchIdx = isVariedLen ? 0 : batchIdx;
            tokenBatchIdx = isVariedLen ? batchIdx : 0;
            chunkOffset = isVariedLen ? gmNumChunks.GetValue(tokenBatchIdx) : 0;
            batchChunks = isVariedLen ? (gmNumChunks.GetValue(tokenBatchIdx + 1) - chunkOffset) : totalChunks;
            tokenOffset = isVariedLen ? gmNumSeq.GetValue(tokenBatchIdx) : 0;
            batchTokens = isVariedLen ? (gmNumSeq.GetValue(tokenBatchIdx + 1) - tokenOffset) : totalTokens;
            chunkIdx = 0;
            headInnerIdx = 0;
        } else {
            chunkIdx = headInnerIdx == PING_PONG_STAGES - 1 ? chunkIdx + 1 : chunkIdx;
            headInnerIdx = (headInnerIdx + 1) % PING_PONG_STAGES;
        }
        
        vHeadIdx = baseHeadIdx + headInnerIdx;
        kHeadIdx = vHeadIdx / headGroups;
        offsets[currStage].isInitialState = chunkIdx == 0; 
        offsets[currStage].isFinalState = chunkIdx == (batchChunks - 1);
        uint64_t vSeqBase = static_cast<uint64_t>(shapeBatchIdx) * vNumHead * totalTokens
            + static_cast<uint64_t>(vHeadIdx) * totalTokens
            + tokenOffset
            + static_cast<uint64_t>(chunkIdx) * chunkSize;
        uint64_t kSeqBase = static_cast<uint64_t>(shapeBatchIdx) * kNumHead * totalTokens
            + static_cast<uint64_t>(kHeadIdx) * totalTokens
            + tokenOffset
            + static_cast<uint64_t>(chunkIdx) * chunkSize;
        offsets[currStage].initialStateOffset = (static_cast<uint64_t>(batchIdx) * vNumHead + vHeadIdx) * kHeadDim * initalStateStride0;
        offsets[currStage].finalStateOffset = (static_cast<uint64_t>(batchIdx) * vNumHead + vHeadIdx) * kHeadDim * vHeadDim;
        offsets[currStage].hSrcOffset = (
            static_cast<uint64_t>(shapeBatchIdx) * vNumHead * totalChunks
            + static_cast<uint64_t>(vHeadIdx) * totalChunks
            + chunkOffset
            + chunkIdx
        ) * kHeadDim * vHeadDim;
        offsets[currStage].hDstOffset = offsets[currStage].hSrcOffset + static_cast<uint64_t>(kHeadDim) * vHeadDim;
        offsets[currStage].uvOffset = vSeqBase * vHeadDim;
        offsets[currStage].wkOffset = kSeqBase * kHeadDim;
        offsets[currStage].wOffset = vSeqBase * kHeadDim;
        offsets[currStage].gOffset = vSeqBase;
        offsets[currStage].hWorkOffset = (cubeCoreIdx * PING_PONG_STAGES + currStage) * kHeadDim * vHeadDim;
        offsets[currStage].vWorkOffset = (cubeCoreIdx * PING_PONG_STAGES + currStage) * chunkSize * vHeadDim;
        offsets[currStage].blockTokens = offsets[currStage].isFinalState ? (batchTokens - chunkIdx * chunkSize) : chunkSize;
        offsets[currStage].vTileStart = vIdx * vBlockSize;
        offsets[currStage].vTileDim = Min(vHeadDim - offsets[currStage].vTileStart, vBlockSize);
        offsets[currStage].isDummyHead = headInnerLoop < PING_PONG_STAGES && headInnerIdx >= headInnerLoop;
        offsets[currStage].batchIdx = batchIdx;
        offsets[currStage].headIdx = vHeadIdx;
        offsets[currStage].chunkIdx = chunkIdx;
        offsets[currStage].slot = headInnerIdx;

        processNewTask = chunkIdx == batchChunks - 1 && headInnerIdx == PING_PONG_STAGES - 1;
        if (processNewTask) {
            if (!pairHeads) {
                taskIdx += cubeCoreNum;
                return;
            }
            uint32_t currLoopIdx = taskIdx / (PING_PONG_STAGES * cubeCoreNum);
            headInnerLoop = ((currLoopIdx + 2 == taskLoops) && hasDummyHead) ? 1 : PING_PONG_STAGES;
            taskIdx = (currLoopIdx + 1) * PING_PONG_STAGES * cubeCoreNum + headInnerLoop * cubeCoreIdx;
        }
    }

    CATLASS_DEVICE
    GDNFwdHOffsets& GetStage1Offsets() {
        return offsets[currStage];
    }
    
    CATLASS_DEVICE
    bool NeedProcessStage1() {
        GDNFwdHOffsets& stage1Offsets = GetStage1Offsets();
        return !(lastLoop || stage1Offsets.isDummyHead);
    }

    CATLASS_DEVICE
    GDNFwdHOffsets& GetStage2Offsets() {
        return offsets[(currStage - 1) % PING_PONG_STAGES];
    }

    CATLASS_DEVICE
    bool NeedProcessStage2() {
        GDNFwdHOffsets& stage2Offsets = GetStage2Offsets();
        return !(iterId == 1 || (!storeFinalState && stage2Offsets.isFinalState) || stage2Offsets.isDummyHead);
    }
};

struct BlockSchedulerGdnFwdHCube : public BlockSchedulerGdnFwdH {
    CATLASS_DEVICE
    BlockSchedulerGdnFwdHCube() {}

    CATLASS_DEVICE
    void Init(GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR tiling, GM_ADDR user) {
        BlockSchedulerGdnFwdH::Init(cu_seqlens, chunk_indices, tiling, user, AscendC::GetBlockIdx(), AscendC::GetBlockNum());
    }

};

struct BlockSchedulerGdnFwdHVec : public BlockSchedulerGdnFwdH {
    CATLASS_DEVICE
    BlockSchedulerGdnFwdHVec() {}

    CATLASS_DEVICE
    void Init(GM_ADDR cu_seqlens, GM_ADDR chunk_indices, GM_ADDR tiling, GM_ADDR user) {
        BlockSchedulerGdnFwdH::Init(cu_seqlens, chunk_indices, tiling, user, AscendC::GetBlockIdx() / AscendC::GetSubBlockNum(), AscendC::GetBlockNum());
    }

};

}  // namespace Catlass::Gemm::Block

#endif  // CATLASS_GEMM_SCHEDULER_GDN_FWD_H_HPP
