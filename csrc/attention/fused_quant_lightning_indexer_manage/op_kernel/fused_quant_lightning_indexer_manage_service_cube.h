/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_quant_lightning_indexer_manage_service_cube.h
 * \brief Optimized C8 cube service for FusedQuantLightningIndexerManage:
 *  - Tile shape upgraded from 128x128 -> 64x256 (K pinned in L0B[kSlot] once per 256-token
 *    block and reused across all query rows; 2x-3x fewer FixpResToGm instructions).
 *  - L0A Q+W pinning across the entire s2 scan whenever actMBaseSize <= 384 (covers all
 *    Q=1..6 @ H=64 and Q=1..8 @ H=32 — 100% of Decode and DSpark MTP-5 production cases).
 *  - LoadData2D(ifTranspose=true) replacing Load3Dv2(enTranspose=1) for LoadSToL0b.
 *  - Contiguous 256-row KeyNd2NzForPA with power-of-2 shift/mask for block_size=128.
 *  - Single end-of-chunk PipeBarrier<PIPE_FIX>() instead of per-tile serialization.
 */
#ifndef FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_SERVICE_CUBE_H
#define FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_SERVICE_CUBE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "fused_quant_lightning_indexer_manage_common.h"

namespace LIMtpC8Kernel {
using namespace LIMtpC8Common;

template <typename LIT>
class LIMatmulMtpC8 {
public:
    using Q_T = typename LIT::queryType;
    using K_T = typename LIT::keyType;
    using MM1_OUT_T = float;

    __aicore__ inline LIMatmulMtpC8(){};
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void InitMm1GlobalTensor(const GlobalTensor<int32_t> &blkTableGm, const GlobalTensor<K_T> &keyGm,
                                               const GlobalTensor<Q_T> &queryGm, const GlobalTensor<MM1_OUT_T> &mm1ResGm,
                                               const GlobalTensor<half> &weightWorkspaceGm);
    __aicore__ inline void InitParams(const ConstInfo &constInfo);
    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const LIMtpC8Common::RunInfo &runInfo);

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {true, true};
    static constexpr uint64_t KEY_BUF_NUM = 3;
    static constexpr uint64_t SL1_BUF_NUM = 4;
    static constexpr uint64_t L0_BUF_NUM = 2;

    // Disjoint non-zero per-pipe-pair event IDs (proven deadlock-free on Ascend 910B C220)
    static constexpr uint32_t KEY_MTE1_MTE2_EVENT = EVENT_ID2;    // +0, +1, +2 (IDs 2, 3, 4)
    static constexpr uint32_t QUERY_MTE1_MTE2_EVENT = EVENT_ID5;  // ID 5
    static constexpr uint32_t KEY_MTE2_MTE1_EVENT = EVENT_ID2;    // ID 2
    static constexpr uint32_t QUERY_MTE2_MTE1_EVENT = EVENT_ID3;  // ID 3

    static constexpr uint32_t L0B_M_MTE1_EVENT = EVENT_ID3;       // +0, +1 (IDs 3, 4)
    static constexpr uint32_t L0B_MTE1_M_EVENT = EVENT_ID2;       // +0, +1 (IDs 2, 3)
    static constexpr uint32_t L0A_M_MTE1_EVENT = EVENT_ID5;       // +0, +1 (IDs 5, 6)
    static constexpr uint32_t L0A_MTE1_M_EVENT = EVENT_ID4;       // ID 4

    static constexpr uint32_t L0C_FIX_M_EVENT = EVENT_ID2;        // +0, +1 (IDs 2, 3)
    static constexpr uint32_t M_FIX_EVENT = EVENT_ID0;            // ID 0
    static constexpr uint32_t SL1_FIX_MTE1_EVENT = EVENT_ID4;     // +0..3 (IDs 4, 5, 6, 7)
    static constexpr uint32_t SL1_MTE1_FIX_EVENT = EVENT_ID1;     // +0..3 (IDs 1, 2, 3, 4)

    static constexpr uint64_t D_BASIC_BLOCK = 128;
    static constexpr uint64_t S2_BASIC_BLOCK = 256;
    static constexpr uint64_t S8_BLOCK_CUBE = 32;

    static constexpr uint64_t D_BASIC_BLOCK_L0 = 128;
    static constexpr uint64_t S2_BASIC_BLOCK_L0 = 256;
    static constexpr uint64_t S1G_BASIC_BLOCK_L0 = 64;
    static constexpr uint64_t MAX_ROWS_PER_WS_BATCH = 4;

    static constexpr uint64_t KEY_BUFFER_OFFSET = S2_BASIC_BLOCK * D_BASIC_BLOCK;            // 32KB int8
    static constexpr uint64_t SL1_BUFFER_OFFSET = S1G_BASIC_BLOCK_L0 * S2_BASIC_BLOCK_L0;    // 16384 half = 32KB
    static constexpr uint64_t L0A_TOTAL_BYTES = 64 * 1024;
    static constexpr uint64_t L0B_TOTAL_BYTES = 64 * 1024;
    static constexpr uint64_t L0A_Q_TILE_S8 = S1G_BASIC_BLOCK_L0 * D_BASIC_BLOCK_L0;         // 8192 int8 = 8KB
    static constexpr uint64_t L0A_PIN_W_BASE_FP16 = 24576;                                   // 48KB byte offset
    static constexpr uint64_t L0A_FALLBACK_W_BASE_FP16 = 8192;                               // 16KB byte offset
    static constexpr uint64_t L0A_FALLBACK_W_STRIDE_FP16 = 1024;                             // 2KB per W slot
    static constexpr uint64_t L0B_SLOT_S8 = S2_BASIC_BLOCK_L0 * D_BASIC_BLOCK_L0;            // 32768 int8 = 32KB
    static constexpr uint64_t L0B_SLOT_FP16 = L0B_SLOT_S8 / 2;                               // 16384 half = 32KB
    static constexpr uint64_t L0C_BUFFER_OFFSET = S1G_BASIC_BLOCK_L0 * S2_BASIC_BLOCK_L0;    // 16384 fp32/i32 = 64KB
    static constexpr uint64_t MAX_PIN_M_BASE = 384;                                          // 48KB Q + 12KB W <= 64KB

protected:
    __aicore__ inline void QueryNd2Nz(const LIMtpC8Common::RunInfo &runInfo);
    __aicore__ inline void WeightDmaCopy(const LIMtpC8Common::RunInfo &runInfo);
    __aicore__ inline void KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                         const LIMtpC8Common::RunInfo &runInfo, uint64_t keySlot);
    __aicore__ inline void LoadQueryTileToL0a(uint64_t l0aByteOffset, uint64_t s1gL1Offset,
                                              uint64_t s1gL0RealSize, uint64_t actMBaseSize);
    __aicore__ inline void LoadWeightRowToL0a(uint64_t l0aFp16Offset, uint64_t s1gWeightOffset);
    __aicore__ inline void LoadKeyToL0b(uint64_t l0bSlot, uint64_t keySlot, uint64_t s2L0RealSize);
    __aicore__ inline void LoadSToL0b(uint64_t l0bSlot, uint64_t sL1Slot, uint64_t s1gSubOffset,
                                      uint64_t s2L0RealSize);
    __aicore__ inline void ComuteL0c(uint64_t cSlot, uint64_t l0aByteOffset, uint64_t l0bSlot,
                                     uint64_t s1gL0RealSize, uint64_t s2L0RealSize);
    __aicore__ inline void ComputeWs(uint64_t cSlot, uint64_t rowInBatch, uint64_t l0aFp16Offset,
                                     uint64_t l0bSlot, uint64_t s2L0RealSize);
    __aicore__ inline void FixpSToL1(uint64_t sL1Slot, uint64_t cSlot,
                                     uint64_t s1gL0RealSize, uint64_t s2L0RealSize);
    __aicore__ inline void FixpResToGm(uint64_t cSlot, uint64_t batchRows, uint64_t s2L0RealSize,
                                       uint64_t s1GmOffset, uint64_t s2GmOffset,
                                       const LIMtpC8Common::RunInfo &runInfo);

    GlobalTensor<int32_t> blkTableGm_;
    GlobalTensor<K_T> keyGm_;
    GlobalTensor<Q_T> queryGm_;
    GlobalTensor<MM1_OUT_T> mm1ResGm_;
    GlobalTensor<half> weightGm_;

    TBuf<TPosition::A1> bufQL1_;
    LocalTensor<Q_T> queryL1_;
    TBuf<TPosition::B1> bufKeyL1_;
    LocalTensor<K_T> keyL1_;
    TBuf<TPosition::A1> bufWeightL1_;
    LocalTensor<half> weightL1_;
    TBuf<TPosition::B1> bufSL1_;
    LocalTensor<half> sL1_;

    TBuf<TPosition::A2> bufL0A_;
    LocalTensor<Q_T> l0a_;
    TBuf<TPosition::B2> bufL0B_;
    LocalTensor<K_T> l0b_;

    TBuf<TPosition::CO1> bufL0C_;
    LocalTensor<int32_t> cL0_;

    uint64_t keyL1BufIdx_ = 0;
    uint64_t l0cBufIdx_ = 0;

    ConstInfo constInfo_;
};

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::InitParams(const ConstInfo &constInfo)
{
    constInfo_ = constInfo;
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::InitBuffers(TPipe *pipe)
{
    uint64_t queryL1Elems =
        LIMtpC8Common::Align(static_cast<uint64_t>(constInfo_.mBaseSize), static_cast<uint64_t>(BLOCK_CUBE)) *
        D_BASIC_BLOCK;
    pipe->InitBuffer(bufQL1_, queryL1Elems * sizeof(Q_T));
    queryL1_ = bufQL1_.Get<Q_T>();
    pipe->InitBuffer(bufKeyL1_, KEY_BUF_NUM * KEY_BUFFER_OFFSET * sizeof(K_T));
    keyL1_ = bufKeyL1_.Get<K_T>();
    pipe->InitBuffer(bufWeightL1_, constInfo_.mBaseSize * BLOCK_CUBE * sizeof(half));
    weightL1_ = bufWeightL1_.Get<half>();
    pipe->InitBuffer(bufSL1_, SL1_BUF_NUM * SL1_BUFFER_OFFSET * sizeof(half));
    sL1_ = bufSL1_.Get<half>();

    pipe->InitBuffer(bufL0A_, L0A_TOTAL_BYTES);
    l0a_ = bufL0A_.Get<Q_T>();
    pipe->InitBuffer(bufL0B_, L0B_TOTAL_BYTES);
    l0b_ = bufL0B_.Get<K_T>();

    pipe->InitBuffer(bufL0C_, L0_BUF_NUM * L0C_BUFFER_OFFSET * sizeof(int32_t));
    cL0_ = bufL0C_.Get<int32_t>();
}

template <typename LIT>
__aicore__ inline void
LIMatmulMtpC8<LIT>::InitMm1GlobalTensor(const GlobalTensor<int32_t> &blkTableGm, const GlobalTensor<K_T> &keyGm,
                                        const GlobalTensor<Q_T> &queryGm, const GlobalTensor<MM1_OUT_T> &mm1ResGm,
                                        const GlobalTensor<half> &weightWorkspaceGm)
{
    blkTableGm_ = blkTableGm;
    keyGm_ = keyGm;
    queryGm_ = queryGm;
    mm1ResGm_ = mm1ResGm;
    weightGm_ = weightWorkspaceGm;
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::ComputeMm1(const LIMtpC8Common::RunInfo &runInfo)
{
    const uint64_t s2GmBaseOffset = runInfo.s2Idx * constInfo_.s2BaseSize;
    const uint64_t s2ProcessSize = runInfo.actualSingleProcessSInnerSize;
    const uint64_t blkCnt = LIMtpC8Common::CeilDiv(s2ProcessSize, S2_BASIC_BLOCK_L0);
    if (blkCnt == 0) {
        return;
    }
    const uint64_t actM = static_cast<uint64_t>(runInfo.actMBaseSize);
    const uint64_t gSize = constInfo_.gSize;
    const uint64_t actS1Rows = (gSize > 0) ? (actM / gSize) : 0;
    const uint64_t totalTiles = LIMtpC8Common::CeilDiv(actM, S1G_BASIC_BLOCK_L0);
    const uint64_t rowsPerTile = (gSize > 0 && gSize <= S1G_BASIC_BLOCK_L0) ? (S1G_BASIC_BLOCK_L0 / gSize) : 1ULL;
    const uint64_t maxTilesPerBatch =
        (rowsPerTile <= MAX_ROWS_PER_WS_BATCH) ? (MAX_ROWS_PER_WS_BATCH / rowsPerTile) : 1ULL;
    const bool pinL0a = (actM <= MAX_PIN_M_BASE);

    if (runInfo.isFirstS2InnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT);
        QueryNd2Nz(runInfo);
        WeightDmaCopy(runInfo);
        SetFlag<HardEvent::MTE2_MTE1>(QUERY_MTE2_MTE1_EVENT);
    }

    // Prefetch first 256-token key block immediately (overlaps with Q+W L0A pinning on MTE1!)
    uint64_t firstKeySlot = keyL1BufIdx_ % KEY_BUF_NUM;
    uint64_t firstS2Size = S2_BASIC_BLOCK_L0 > s2ProcessSize ? s2ProcessSize : S2_BASIC_BLOCK_L0;
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + firstKeySlot);
    KeyNd2NzForPA(firstS2Size, s2GmBaseOffset, runInfo, firstKeySlot);
    SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE2_MTE1_EVENT);

    if (runInfo.isFirstS2InnerLoop) {
        WaitFlag<HardEvent::MTE2_MTE1>(QUERY_MTE2_MTE1_EVENT);
        if (pinL0a) {
            WaitFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 0);
            WaitFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 1);
            for (uint64_t tile = 0; tile < totalTiles; ++tile) {
                uint64_t s1gOff = tile * S1G_BASIC_BLOCK_L0;
                uint64_t s1gReal = s1gOff + S1G_BASIC_BLOCK_L0 > actM ? actM - s1gOff : S1G_BASIC_BLOCK_L0;
                LoadQueryTileToL0a(tile * L0A_Q_TILE_S8, s1gOff, s1gReal, actM);
            }
            for (uint64_t r = 0; r < actS1Rows; ++r) {
                LoadWeightRowToL0a(L0A_PIN_W_BASE_FP16 + r * gSize * BLOCK_CUBE, r * gSize);
            }
            SetFlag<HardEvent::MTE1_M>(L0A_MTE1_M_EVENT);
            WaitFlag<HardEvent::MTE1_M>(L0A_MTE1_M_EVENT);
        }
    }

    if (totalTiles == 1 && pinL0a) {
        // Interleaved QK(b) || WS(b-1) zero-bubble pipeline for single-tile blocks (Q=1 @ H=64, Q=1..2 @ H=32)
        uint64_t prevS2Off = 0;
        uint64_t prevS2Real = 0;
        for (uint64_t b = 0; b < blkCnt; ++b) {
            const uint64_t s2BlockOff = b * S2_BASIC_BLOCK_L0;
            const uint64_t s2L0RealSize =
                s2BlockOff + S2_BASIC_BLOCK_L0 > s2ProcessSize ? s2ProcessSize - s2BlockOff : S2_BASIC_BLOCK_L0;
            const uint64_t curKeySlot = keyL1BufIdx_ % KEY_BUF_NUM;
            const uint64_t kSlot = 0;
            const uint64_t sSlot = 1;
            const uint64_t curSL1 = b % 2;

            WaitFlag<HardEvent::MTE2_MTE1>(KEY_MTE2_MTE1_EVENT);
            WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + kSlot);
            LoadKeyToL0b(kSlot, curKeySlot, s2L0RealSize);
            SetFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + kSlot);
            SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + curKeySlot);
            keyL1BufIdx_++;

            if (b + 1 < blkCnt) {
                const uint64_t nextKeySlot = keyL1BufIdx_ % KEY_BUF_NUM;
                const uint64_t nextS2Off = (b + 1) * S2_BASIC_BLOCK_L0;
                const uint64_t nextS2Size =
                    nextS2Off + S2_BASIC_BLOCK_L0 > s2ProcessSize ? s2ProcessSize - nextS2Off : S2_BASIC_BLOCK_L0;
                WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + nextKeySlot);
                KeyNd2NzForPA(nextS2Size, s2GmBaseOffset + nextS2Off, runInfo, nextKeySlot);
                SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE2_MTE1_EVENT);
            }

            const uint64_t qkCSlot = l0cBufIdx_ % L0_BUF_NUM;
            WaitFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + kSlot);
            WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + qkCSlot);
            ComuteL0c(qkCSlot, 0, kSlot, actM, s2L0RealSize);
            SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + kSlot);
            FixpSToL1(curSL1, qkCSlot, actM, s2L0RealSize);
            SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + qkCSlot);
            SetFlag<HardEvent::FIX_MTE1>(SL1_FIX_MTE1_EVENT + curSL1);
            l0cBufIdx_++;

            if (b > 0) {
                const uint64_t prevSL1 = (b - 1) % 2;
                const uint64_t wsCSlot = l0cBufIdx_ % L0_BUF_NUM;
                WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + wsCSlot);
                WaitFlag<HardEvent::FIX_MTE1>(SL1_FIX_MTE1_EVENT + prevSL1);
                for (uint64_t r = 0; r < actS1Rows; ++r) {
                    WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + sSlot);
                    LoadSToL0b(sSlot, prevSL1, r * gSize, prevS2Real);
                    if (r + 1 == actS1Rows) {
                        SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + prevSL1);
                    }
                    SetFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + sSlot);
                    WaitFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + sSlot);
                    ComputeWs(wsCSlot, r, L0A_PIN_W_BASE_FP16 + r * gSize * BLOCK_CUBE, sSlot, prevS2Real);
                    SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + sSlot);
                }
                FixpResToGm(wsCSlot, actS1Rows, prevS2Real, 0, prevS2Off, runInfo);
                SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + wsCSlot);
                l0cBufIdx_++;
            }
            prevS2Off = s2BlockOff;
            prevS2Real = s2L0RealSize;
        }
        // Epilogue WS for last block (blkCnt - 1)
        const uint64_t lastSL1 = (blkCnt - 1) % 2;
        const uint64_t wsCSlot = l0cBufIdx_ % L0_BUF_NUM;
        WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + wsCSlot);
        WaitFlag<HardEvent::FIX_MTE1>(SL1_FIX_MTE1_EVENT + lastSL1);
        for (uint64_t r = 0; r < actS1Rows; ++r) {
            const uint64_t sSlot = 1;
            WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + sSlot);
            LoadSToL0b(sSlot, lastSL1, r * gSize, prevS2Real);
            if (r + 1 == actS1Rows) {
                SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + lastSL1);
            }
            SetFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + sSlot);
            WaitFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + sSlot);
            ComputeWs(wsCSlot, r, L0A_PIN_W_BASE_FP16 + r * gSize * BLOCK_CUBE, sSlot, prevS2Real);
            SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + sSlot);
        }
        FixpResToGm(wsCSlot, actS1Rows, prevS2Real, 0, prevS2Off, runInfo);
        SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + wsCSlot);
        l0cBufIdx_++;

        if (runInfo.isLastS2InnerLoop) {
            SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 0);
            SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 1);
            SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT);
        }
        PipeBarrier<PIPE_FIX>();
        return;
    }

    uint64_t l0aFbIdx = 0;
    for (uint64_t b = 0; b < blkCnt; ++b) {
        const uint64_t s2BlockOff = b * S2_BASIC_BLOCK_L0;
        const uint64_t s2L0RealSize =
            s2BlockOff + S2_BASIC_BLOCK_L0 > s2ProcessSize ? s2ProcessSize - s2BlockOff : S2_BASIC_BLOCK_L0;
        const uint64_t curKeySlot = keyL1BufIdx_ % KEY_BUF_NUM;
        const uint64_t kSlot = b % 2;
        const uint64_t otherSlot = 1 - kSlot;

        // Load K(b) into L0B[kSlot] ONCE and release keyL1[curKeySlot] immediately
        WaitFlag<HardEvent::MTE2_MTE1>(KEY_MTE2_MTE1_EVENT);
        WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + kSlot);
        LoadKeyToL0b(kSlot, curKeySlot, s2L0RealSize);
        SetFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + kSlot);
        SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + curKeySlot);
        keyL1BufIdx_++;

        // Issue MTE2 prefetch for K(b+1) right away so it overlaps with all QK + WS of block b!
        if (b + 1 < blkCnt) {
            const uint64_t nextKeySlot = keyL1BufIdx_ % KEY_BUF_NUM;
            const uint64_t nextS2Off = (b + 1) * S2_BASIC_BLOCK_L0;
            const uint64_t nextS2Size =
                nextS2Off + S2_BASIC_BLOCK_L0 > s2ProcessSize ? s2ProcessSize - nextS2Off : S2_BASIC_BLOCK_L0;
            WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + nextKeySlot);
            KeyNd2NzForPA(nextS2Size, s2GmBaseOffset + nextS2Off, runInfo, nextKeySlot);
            SetFlag<HardEvent::MTE2_MTE1>(KEY_MTE2_MTE1_EVENT);
        }

        // Wait once for K(b) in L0B[kSlot]; reuse across all tile batches of block b!
        WaitFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + kSlot);

        for (uint64_t batchStartTile = 0; batchStartTile < totalTiles; batchStartTile += maxTilesPerBatch) {
            const uint64_t batchTiles =
                batchStartTile + maxTilesPerBatch > totalTiles ? totalTiles - batchStartTile : maxTilesPerBatch;
            const uint64_t batchStartRow = batchStartTile * rowsPerTile;
            const uint64_t maxBatchRows = batchTiles * rowsPerTile;
            const uint64_t batchRows =
                batchStartRow + maxBatchRows > actS1Rows ? actS1Rows - batchStartRow : maxBatchRows;
            const bool isLastBatchOfBlk = (batchStartTile + batchTiles == totalTiles);

            // ---------------- Phase 1: QK(0..batchTiles-1) -> FixpSToL1(sL1[0..batchTiles-1]) ----------------
            for (uint64_t t = 0; t < batchTiles; ++t) {
                const uint64_t tileIdx = batchStartTile + t;
                const uint64_t s1gOff = tileIdx * S1G_BASIC_BLOCK_L0;
                const uint64_t s1gReal = s1gOff + S1G_BASIC_BLOCK_L0 > actM ? actM - s1gOff : S1G_BASIC_BLOCK_L0;
                const uint64_t qkCSlot = l0cBufIdx_ % L0_BUF_NUM;

                uint64_t qL0aOff = 0;
                uint64_t fbSlot = 0;
                if (pinL0a) {
                    qL0aOff = tileIdx * L0A_Q_TILE_S8;
                } else {
                    fbSlot = l0aFbIdx % 2;
                    qL0aOff = fbSlot * L0A_Q_TILE_S8;
                    WaitFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + fbSlot);
                    LoadQueryTileToL0a(qL0aOff, s1gOff, s1gReal, actM);
                    SetFlag<HardEvent::MTE1_M>(L0A_MTE1_M_EVENT);
                    WaitFlag<HardEvent::MTE1_M>(L0A_MTE1_M_EVENT);
                }

                WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + qkCSlot);
                ComuteL0c(qkCSlot, qL0aOff, kSlot, s1gReal, s2L0RealSize);
                if (!pinL0a) {
                    SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + fbSlot);
                    l0aFbIdx++;
                }
                FixpSToL1(t, qkCSlot, s1gReal, s2L0RealSize);
                SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + qkCSlot);
                SetFlag<HardEvent::FIX_MTE1>(SL1_FIX_MTE1_EVENT + t);
                l0cBufIdx_++;

                // Overlap LoadSToL0b(row 0) into L0B[otherSlot] while QK(1..) runs on PIPE_M!
                if (t == 0) {
                    WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + otherSlot);
                    WaitFlag<HardEvent::FIX_MTE1>(SL1_FIX_MTE1_EVENT + 0);
                    LoadSToL0b(otherSlot, 0, 0, s2L0RealSize);
                    if (rowsPerTile == 1 || batchRows == 1) {
                        SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 0);
                    }
                    SetFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + otherSlot);
                }
            }

            // Release L0B[kSlot] after the last QK batch of block b so Phase 2 can double-buffer L0B!
            if (isLastBatchOfBlk) {
                SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + kSlot);
            }

            // ---------------- Phase 2: WS(0..batchRows-1) -> 1 multi-row FixpResToGm ----------------
            const uint64_t wsCSlot = l0cBufIdx_ % L0_BUF_NUM;
            WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + wsCSlot);
            for (uint64_t r = 0; r < batchRows; ++r) {
                const uint64_t t = r / rowsPerTile;
                const uint64_t subRow = r % rowsPerTile;
                const uint64_t globalRow = batchStartRow + r;
                const uint64_t sSlot = isLastBatchOfBlk ? ((otherSlot + r) % 2) : otherSlot;

                if (r > 0) {
                    WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + sSlot);
                    if (subRow == 0) {
                        WaitFlag<HardEvent::FIX_MTE1>(SL1_FIX_MTE1_EVENT + t);
                    }
                    LoadSToL0b(sSlot, t, subRow * gSize, s2L0RealSize);
                    if (subRow + 1 == rowsPerTile || r + 1 == batchRows) {
                        SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + t);
                    }
                    SetFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + sSlot);
                }

                uint64_t wL0aFp16Off = 0;
                uint64_t fbSlot = 0;
                if (pinL0a) {
                    wL0aFp16Off = L0A_PIN_W_BASE_FP16 + globalRow * gSize * BLOCK_CUBE;
                } else {
                    fbSlot = l0aFbIdx % 2;
                    wL0aFp16Off = L0A_FALLBACK_W_BASE_FP16 + fbSlot * L0A_FALLBACK_W_STRIDE_FP16;
                    WaitFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + fbSlot);
                    LoadWeightRowToL0a(wL0aFp16Off, globalRow * gSize);
                    SetFlag<HardEvent::MTE1_M>(L0A_MTE1_M_EVENT);
                    WaitFlag<HardEvent::MTE1_M>(L0A_MTE1_M_EVENT);
                }

                WaitFlag<HardEvent::MTE1_M>(L0B_MTE1_M_EVENT + sSlot);
                ComputeWs(wsCSlot, r, wL0aFp16Off, sSlot, s2L0RealSize);
                SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + sSlot);
                if (!pinL0a) {
                    SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + fbSlot);
                    l0aFbIdx++;
                }
            }
            FixpResToGm(wsCSlot, batchRows, s2L0RealSize, batchStartRow, s2BlockOff, runInfo);
            SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + wsCSlot);
            l0cBufIdx_++;
        }
    }

    if (runInfo.isLastS2InnerLoop) {
        if (pinL0a) {
            SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 0);
            SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 1);
        }
        SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT);
    }
    // Single end-of-chunk PIPE_FIX drain before CrossCoreSetFlag(syncC1V1)
    PipeBarrier<PIPE_FIX>();
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::KeyNd2NzForPA(uint64_t s2L1RealSize, uint64_t s2GmOffset,
                                                         const LIMtpC8Common::RunInfo &runInfo, uint64_t keySlot)
{
    const uint64_t dstC0Stride = CeilAlign(s2L1RealSize, static_cast<uint64_t>(BLOCK_CUBE));
    const uint64_t keyBufBase = keySlot * KEY_BUFFER_OFFSET;
    const uint64_t kBlkSz = constInfo_.kCacheBlockSize;
    const uint64_t blkStrideElems = kBlkSz * constInfo_.kHeadNum * constInfo_.headDim;
    const uint64_t batchBlkBase = static_cast<uint64_t>(runInfo.bIdx) * constInfo_.maxBlockNumPerBatch;
    uint64_t s2L1Offset = 0;
    while (s2L1Offset < s2L1RealSize) {
        const uint64_t absPos = s2GmOffset + s2L1Offset;
        const uint64_t s2BlkId = (kBlkSz == 128ULL) ? (absPos >> 7ULL) : (absPos / kBlkSz);
        const uint64_t s2BlkOffset = (kBlkSz == 128ULL) ? (absPos & 127ULL) : (absPos % kBlkSz);
        const uint64_t keyGmOffset =
            static_cast<uint64_t>(blkTableGm_.GetValue(batchBlkBase + s2BlkId)) * blkStrideElems +
            s2BlkOffset * constInfo_.headDim;
        const uint64_t remainL1 = s2L1RealSize - s2L1Offset;
        const uint64_t remainBlk = kBlkSz - s2BlkOffset;
        const uint64_t s2Mte2Size = remainL1 < remainBlk ? remainL1 : remainBlk;
        Nd2NzParams nd2nzPara;
        nd2nzPara.ndNum = 1;
        nd2nzPara.nValue = s2Mte2Size;
        nd2nzPara.dValue = constInfo_.headDim;
        nd2nzPara.srcDValue = constInfo_.headDim;
        nd2nzPara.dstNzC0Stride = dstC0Stride;
        nd2nzPara.dstNzNStride = 1;
        nd2nzPara.srcNdMatrixStride = 0;
        nd2nzPara.dstNzMatrixStride = 0;
        DataCopy(keyL1_[keyBufBase + s2L1Offset * S8_BLOCK_CUBE], keyGm_[keyGmOffset], nd2nzPara);
        s2L1Offset += s2Mte2Size;
    }
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::QueryNd2Nz(const LIMtpC8Common::RunInfo &runInfo)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = runInfo.actMBaseSize;
    nd2nzPara.dValue = constInfo_.headDim;
    nd2nzPara.srcDValue = constInfo_.headDim;
    nd2nzPara.dstNzC0Stride = CeilAlign(runInfo.actMBaseSize, static_cast<uint64_t>(BLOCK_CUBE));
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(queryL1_, queryGm_[runInfo.tensorQueryOffset], nd2nzPara);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::WeightDmaCopy(const LIMtpC8Common::RunInfo &runInfo)
{
    DataCopyParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = runInfo.actMBaseSize;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopy(weightL1_, weightGm_[0], copyInParams);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::LoadQueryTileToL0a(uint64_t l0aByteOffset, uint64_t s1gL1Offset,
                                                              uint64_t s1gL0RealSize, uint64_t actMBaseSize)
{
    LoadData3DParamsV2<Q_T> loadData3DParams;
    loadData3DParams.l1H = CeilDiv(actMBaseSize, static_cast<uint64_t>(BLOCK_CUBE));
    loadData3DParams.l1W = BLOCK_CUBE;
    loadData3DParams.channelSize = constInfo_.headDim;

    loadData3DParams.padList[0] = 0;
    loadData3DParams.padList[1] = 0;
    loadData3DParams.padList[2] = 0;
    loadData3DParams.padList[3] = 255;

    loadData3DParams.mExtension = CeilAlign(s1gL0RealSize, static_cast<uint64_t>(BLOCK_CUBE));
    loadData3DParams.kExtension = constInfo_.headDim;
    loadData3DParams.mStartPt = s1gL1Offset;
    loadData3DParams.kStartPt = 0;
    loadData3DParams.strideW = 1;
    loadData3DParams.strideH = 1;
    loadData3DParams.filterW = 1;
    loadData3DParams.filterSizeW = (1 >> 8) & 255;
    loadData3DParams.filterH = 1;
    loadData3DParams.filterSizeH = (1 >> 8) & 255;
    loadData3DParams.dilationFilterW = 1;
    loadData3DParams.dilationFilterH = 1;
    loadData3DParams.enTranspose = 0;
    loadData3DParams.fMatrixCtrl = 0;

    LoadData<Q_T, LOAD3DV2_CONFIG>(l0a_[l0aByteOffset], queryL1_, loadData3DParams);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::LoadKeyToL0b(uint64_t l0bSlot, uint64_t keySlot, uint64_t s2L0RealSize)
{
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes =
        CeilDiv(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE)) * CeilDiv(constInfo_.headDim, S8_BLOCK_CUBE);
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(l0b_[l0bSlot * L0B_SLOT_S8], keyL1_[keySlot * KEY_BUFFER_OFFSET], loadData2DParams);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::LoadSToL0b(uint64_t l0bSlot, uint64_t sL1Slot, uint64_t s1gSubOffset,
                                                      uint64_t s2L0RealSize)
{
    const uint64_t mStartBlock = s1gSubOffset / BLOCK_CUBE;
    const uint64_t kBlocks = constInfo_.gSize / BLOCK_CUBE;
    const uint64_t nBlocks = CeilDiv(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE));
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = nBlocks;
    loadData2DParams.srcStride = S1G_BASIC_BLOCK_L0 / BLOCK_CUBE;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = true;
    LocalTensor<half> l0bHalf = l0b_.template ReinterpretCast<half>()[l0bSlot * L0B_SLOT_FP16];
    LocalTensor<half> sL1Base = sL1_[sL1Slot * SL1_BUFFER_OFFSET];
    for (uint64_t kb = 0; kb < kBlocks; ++kb) {
        LoadData(l0bHalf[kb * nBlocks * 256ULL], sL1Base[(mStartBlock + kb) * 256ULL], loadData2DParams);
    }
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::LoadWeightRowToL0a(uint64_t l0aFp16Offset, uint64_t s1gWeightOffset)
{
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    loadData2DParams.repeatTimes = CeilDiv(constInfo_.gSize, static_cast<uint64_t>(BLOCK_CUBE));
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = true;
    LoadData(l0a_.template ReinterpretCast<half>()[l0aFp16Offset],
             weightL1_[s1gWeightOffset * BLOCK_CUBE], loadData2DParams);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::ComuteL0c(uint64_t cSlot, uint64_t l0aByteOffset, uint64_t l0bSlot,
                                                     uint64_t s1gL0RealSize, uint64_t s2L0RealSize)
{
    MmadParams mmadParams;
    mmadParams.m = CeilAlign(s1gL0RealSize, static_cast<uint64_t>(BLOCK_CUBE));
    mmadParams.n = s2L0RealSize;
    mmadParams.k = constInfo_.headDim;
    mmadParams.cmatrixInitVal = true;
    mmadParams.cmatrixSource = false;
    Mmad(cL0_[cSlot * L0C_BUFFER_OFFSET], l0a_[l0aByteOffset], l0b_[l0bSlot * L0B_SLOT_S8], mmadParams);
    if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
        PipeBarrier<PIPE_M>();
    }
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::ComputeWs(uint64_t cSlot, uint64_t rowInBatch, uint64_t l0aFp16Offset,
                                                     uint64_t l0bSlot, uint64_t s2L0RealSize)
{
    MmadParams mmadParams;
    mmadParams.m = BLOCK_CUBE;
    mmadParams.n = s2L0RealSize;
    mmadParams.k = constInfo_.gSize;
    mmadParams.cmatrixInitVal = true;
    mmadParams.cmatrixSource = false;
    Mmad(cL0_.template ReinterpretCast<float>()[cSlot * L0C_BUFFER_OFFSET +
                                                rowInBatch * BLOCK_CUBE * S2_BASIC_BLOCK_L0],
         l0a_.template ReinterpretCast<half>()[l0aFp16Offset],
         l0b_.template ReinterpretCast<half>()[l0bSlot * L0B_SLOT_FP16], mmadParams);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::FixpSToL1(uint64_t sL1Slot, uint64_t cSlot,
                                                     uint64_t s1gL0RealSize, uint64_t s2L0RealSize)
{
    SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    WaitFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + sL1Slot);
    DataCopyCO12DstParams params;
    params.mSize = CeilAlign(s1gL0RealSize, static_cast<uint64_t>(BLOCK_CUBE));
    params.nSize = CeilAlign(s2L0RealSize, static_cast<uint64_t>(BLOCK_CUBE));
    params.dstStride = S1G_BASIC_BLOCK_L0;
    params.srcStride = params.mSize;
    params.quantPre = QuantMode_t::DEQF16;
    params.reluPre = 1;
    params.channelSplit = 0;
    params.nz2ndEn = 0;
    SetFixpipePreQuantFlag(0x3a800000);
    DataCopy(sL1_[sL1Slot * SL1_BUFFER_OFFSET], cL0_[cSlot * L0C_BUFFER_OFFSET], params);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::FixpResToGm(uint64_t cSlot, uint64_t batchRows, uint64_t s2L0RealSize,
                                                       uint64_t s1GmOffset, uint64_t s2GmOffset,
                                                       const LIMtpC8Common::RunInfo &runInfo)
{
    SetFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    WaitFlag<HardEvent::M_FIX>(M_FIX_EVENT);
    AscendC::DataCopyCO12DstParams intriParams;
    intriParams.mSize = 1;
    intriParams.nSize = s2L0RealSize;
    intriParams.dstStride = constInfo_.s2BaseSize;
    intriParams.srcStride = BLOCK_CUBE;
    intriParams.quantPre = QuantMode_t::NoQuant;
    intriParams.nz2ndEn = true;
    intriParams.reluPre = 0;
    // Each row in cL0 sits BLOCK_CUBE * S2_BASIC_BLOCK_L0 = 16 * 256 = 4096 fp32 elements
    // (= 16 fractals of 256 elements) apart, independent of gSize.
    AscendC::SetFixpipeNz2ndFlag(batchRows, S2_BASIC_BLOCK_L0 / BLOCK_CUBE, constInfo_.s2BaseSize);
    AscendC::DataCopy(
        mm1ResGm_[(runInfo.loop % 2) * constInfo_.s1BaseSize * constInfo_.s2BaseSize +
                  s1GmOffset * constInfo_.s2BaseSize + s2GmOffset],
        cL0_.template ReinterpretCast<float>()[cSlot * L0C_BUFFER_OFFSET], intriParams);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::AllocEventID()
{
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    SetFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 2);
    SetFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT);

    SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + 0);
    SetFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + 1);
    SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 0);
    SetFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 1);

    SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + 0);
    SetFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + 1);

    SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 0);
    SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 1);
    SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 2);
    SetFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 3);
}

template <typename LIT>
__aicore__ inline void LIMatmulMtpC8<LIT>::FreeEventID()
{
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 0);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 1);
    WaitFlag<HardEvent::MTE1_MTE2>(KEY_MTE1_MTE2_EVENT + 2);
    WaitFlag<HardEvent::MTE1_MTE2>(QUERY_MTE1_MTE2_EVENT);

    WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + 0);
    WaitFlag<HardEvent::M_MTE1>(L0B_M_MTE1_EVENT + 1);
    WaitFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 0);
    WaitFlag<HardEvent::M_MTE1>(L0A_M_MTE1_EVENT + 1);

    WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + 0);
    WaitFlag<HardEvent::FIX_M>(L0C_FIX_M_EVENT + 1);

    WaitFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 0);
    WaitFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 1);
    WaitFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 2);
    WaitFlag<HardEvent::MTE1_FIX>(SL1_MTE1_FIX_EVENT + 3);
}

} // namespace LIMtpC8Kernel
#endif // FUSED_QUANT_LIGHTNING_INDEXER_MANAGE_SERVICE_CUBE_H
