/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file key_pool_block_cube.h
 * \brief
 */

#ifndef KEY_POOL_BLOCK_CUBE_H
#define KEY_POOL_BLOCK_CUBE_H

#include "key_pool_comm_arch35.h"
#include "key_pool_tools.h"

using namespace AscendC;

namespace KeyPool {

template <typename COMP>
class KeyPoolBlockCube {
    using MM1_OUT_T = float;

public:
    __aicore__ inline KeyPoolBlockCube(){};
    __aicore__ inline void InitParams(const ConstInfo& constInfo, const KeyPoolTools<COMP>& tools);
    __aicore__ inline void Init(__gm__ uint8_t* hidden_states, __gm__ uint8_t* wk, __gm__ uint8_t* gateWeight,
                                __gm__ uint8_t* stateCache, __gm__ uint8_t* ape, __gm__ uint8_t* cacheBlockTable,
                                __gm__ uint8_t* seqLens, __gm__ uint8_t* seqUsed, __gm__ uint8_t* startPos,
                                __gm__ uint8_t* pooledKeyOut);
    __aicore__ inline void InitBuffers(TPipe* pipe);
    __aicore__ inline void InitGlobalBuffers(const GlobalTensor<MM1_OUT_T>& kvMm1ResGm,
                                             const GlobalTensor<MM1_OUT_T>& scoreMm1ResGm);
    __aicore__ inline void AllocEventID(TPipe* pipe);
    __aicore__ inline void FreeEventID(TPipe* pipe);
    __aicore__ inline void ComputeMm1(const RunInfo& info);

private:
    using T = float;
    using HIDDEN_STATES_T = typename COMP::hiddenStatesType;

    __aicore__ inline uint32_t GetMSize(const RunInfo& info, uint32_t coffId);
    __aicore__ inline void CopyXGmToL1(const RunInfo& info, LocalTensor<HIDDEN_STATES_T> xL1Tensor, uint32_t hIdx,
                                       uint32_t kBase);
    __aicore__ inline void CopyWeightGmToL1(LocalTensor<HIDDEN_STATES_T> wL1Tensor, uint32_t hIdx, uint32_t kBase,
                                            uint32_t coffId);
    __aicore__ inline void LoadAToL0(const RunInfo& info, LocalTensor<HIDDEN_STATES_T> aL0Tensor,
                                     LocalTensor<HIDDEN_STATES_T> xL1Tensor, uint32_t kStart, uint32_t kBase,
                                     uint32_t mStart, uint32_t mDealSize);
    __aicore__ inline void LoadBToL0(const RunInfo& info, LocalTensor<HIDDEN_STATES_T> bL0Tensor,
                                     LocalTensor<HIDDEN_STATES_T> wL1Tensor, uint32_t kStart, uint32_t kBase,
                                     uint32_t nStart, uint32_t nDealSize);
    __aicore__ inline void MatrixMmad(LocalTensor<T> cL0Tensor, LocalTensor<HIDDEN_STATES_T> aL0Tensor,
                                      LocalTensor<HIDDEN_STATES_T> bL0Tensor, uint32_t mActSize, uint32_t nDealSize,
                                      uint32_t kActSize, bool isInitL0C);
    __aicore__ inline void CopyOutMm1Res(const RunInfo& info, LocalTensor<T> cL0Tensor, uint32_t coffId,
                                         uint32_t mStart, uint32_t mDealSize, uint32_t nStart, uint32_t nDealSize);

    ConstInfo constInfo_ = {};
    KeyPoolTools<COMP> tools_;

    // GM
    GlobalTensor<HIDDEN_STATES_T> hiddenStatesGm_;
    GlobalTensor<HIDDEN_STATES_T> wkvGm_;
    GlobalTensor<HIDDEN_STATES_T> wgateGm_;
    GlobalTensor<MM1_OUT_T> kvMm1ResGm;
    GlobalTensor<MM1_OUT_T> scoreMm1ResGm;
    GlobalTensor<int32_t> cuSeqlensGm_;
    GlobalTensor<int32_t> sequsedGm_;
    GlobalTensor<int32_t> startPosGm_;
    bool isExistSeqUsed = false;

    // =================================L1 Buffer=================================
    static constexpr uint32_t L1_X_SIZE = 128 * BUFFER_SIZE_BYTE_1K;
    // For H=D=128 FP32, the paired 64x128 weights occupy 64 KiB; the
    // existing 128 KiB allocation was sized for a 2x wider low-precision K.
    static constexpr uint32_t L1_W_SIZE =
        IsSameType<HIDDEN_STATES_T, float>::value ? 64 * BUFFER_SIZE_BYTE_1K : 128 * BUFFER_SIZE_BYTE_1K;
    // L1 Buffer
    TBuf<TPosition::A1> xBufL1;
    TBuf<TPosition::A1> wBufL1;
    // =================================L0 Buffer=================================
    // L0 buffer size
    // Keep the per-buffer L0 footprint at 32 KiB.  FP32 doubles bytes per
    // element, so its M/N tile dimensions are halved below.
    static constexpr uint32_t L0A_PP_SIZE = BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t L0B_PP_SIZE = BUFFER_SIZE_BYTE_32K;
    static constexpr uint32_t L0C_PP_SIZE = BUFFER_SIZE_BYTE_64K; // (128 * 2) * 64 * 4 = 64k
    // L0_A
    TBuf<TPosition::A2> tmpBufL0A;
    // L0_B
    TBuf<TPosition::B2> tmpBufL0B;
    // L0_C
    TBuf<TPosition::CO1> tmpBufL0C;
    // =================================Event&Buffer ID===========================
    // mte2 <> mte1 EventID
    static constexpr uint32_t X_EVENT0 = EVENT_ID0;
    static constexpr uint32_t X_EVENT1 = EVENT_ID1;
    uint32_t xBufId = 0; // 用于DB计数
    static constexpr uint32_t W_EVENT0 = EVENT_ID4;
    static constexpr uint32_t W_EVENT1 = EVENT_ID5;
    static constexpr uint32_t W_EVENT2 = EVENT_ID6;
    static constexpr uint32_t W_EVENT3 = EVENT_ID7;
    uint32_t wBufId = 0; // 用于DB计数
    // mte1 <> mmad EventID
    static constexpr uint32_t L0AB_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0AB_EVENT1 = EVENT_ID4;
    uint32_t l0abBufId = 0;
    // mmad <> fixpipe EventID
    static constexpr uint32_t L0C_EVENT0 = EVENT_ID0; // 每块L0C单独分配EVENT_ID
    static constexpr uint32_t L0C_EVENT1 = EVENT_ID1;
    static constexpr uint32_t L0C_EVENT2 = EVENT_ID2;
    static constexpr uint32_t L0C_EVENT3 = EVENT_ID3;
    uint32_t l0cBufId = 0;

    // =================================Loop======================================
    uint32_t curBIdx_ = 0;
    uint32_t curSIdx_ = 0;
};

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::InitParams(const ConstInfo& constInfo, const KeyPoolTools<COMP>& tools)
{
    this->constInfo_ = constInfo;
    this->tools_ = tools;
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::Init(__gm__ uint8_t* hidden_states, __gm__ uint8_t* wk,
                                                    __gm__ uint8_t* gateWeight, __gm__ uint8_t* stateCache,
                                                    __gm__ uint8_t* ape, __gm__ uint8_t* cacheBlockTable,
                                                    __gm__ uint8_t* seqLens, __gm__ uint8_t* seqUsed,
                                                    __gm__ uint8_t* startPos, __gm__ uint8_t* pooledKeyOut)
{
    hiddenStatesGm_.SetGlobalBuffer((__gm__ HIDDEN_STATES_T*)hidden_states);
    wkvGm_.SetGlobalBuffer((__gm__ HIDDEN_STATES_T*)wk);
    wgateGm_.SetGlobalBuffer((__gm__ HIDDEN_STATES_T*)gateWeight);
    startPosGm_.SetGlobalBuffer((__gm__ int32_t*)startPos);
    isExistSeqUsed = (seqUsed != nullptr);
    if (isExistSeqUsed) {
        sequsedGm_.SetGlobalBuffer((__gm__ int32_t*)seqUsed);
    }
    if constexpr (COMP::hiddenStatesLayout == HIDDEN_STATES_LAYOUT::TH) {
        cuSeqlensGm_.SetGlobalBuffer((__gm__ int32_t*)seqLens);
    }
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::InitBuffers(TPipe* pipe)
{
    // L1
    // 1. coff=1时, mBase=256, kL1=256, X单次拷贝到L1的数据量最大为mBase*kL1*sizeof(BF16/FP16)=256*256*2=128K
    // 2. coff=2时, mBase=128, kL1=256, r最大为128, X单次拷贝到L1的最大数据量为(128+r)*kL1*sizeof(BF16/FP16)<=128K
    pipe->InitBuffer(xBufL1, L1_X_SIZE * 2);
    // dBaseSize<=64, wkv和wgate各一份, kL1=256, 右矩阵为dBaseSize*2*sizeof(BF16/FP16)<=64K
    // cur和pre循环使用, 2份buffer就足够
    pipe->InitBuffer(wBufL1, L1_W_SIZE * 2);

    // L0
    pipe->InitBuffer(tmpBufL0A, L0A_PP_SIZE * 2);
    pipe->InitBuffer(tmpBufL0B, L0B_PP_SIZE * 2);
    pipe->InitBuffer(tmpBufL0C, L0C_PP_SIZE * 4);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::InitGlobalBuffers(const GlobalTensor<MM1_OUT_T>& kvMm1ResGm,
                                                                 const GlobalTensor<MM1_OUT_T>& scoreMm1ResGm)
{
    this->kvMm1ResGm = kvMm1ResGm;
    this->scoreMm1ResGm = scoreMm1ResGm;
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::AllocEventID(TPipe* pipe)
{
    SetFlag<HardEvent::MTE1_MTE2>(X_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(X_EVENT1);

    SetFlag<HardEvent::MTE1_MTE2>(W_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(W_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(W_EVENT2);
    SetFlag<HardEvent::MTE1_MTE2>(W_EVENT3);

    SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0AB_EVENT1);

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT2);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT3);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::FreeEventID(TPipe* pipe)
{
    WaitFlag<HardEvent::MTE1_MTE2>(X_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(X_EVENT1);

    WaitFlag<HardEvent::MTE1_MTE2>(W_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(W_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(W_EVENT2);
    WaitFlag<HardEvent::MTE1_MTE2>(W_EVENT3);

    WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT1);

    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT2);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT3);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::CopyXGmToL1(const RunInfo& info, LocalTensor<HIDDEN_STATES_T> xL1Tensor,
                                                           uint32_t hIdx, uint32_t kBase)
{
    uint64_t tStart = tools_.GetTIdxByBatch(info.bStart) + info.sStart; // 此基本块在整个序列中的位置
    uint32_t copySeqCnt = info.dealSeqCnt;                              // 此基本块处理的长度

    uint32_t xL1Offset = 0 * BlockElementNum<HIDDEN_STATES_T>();
    uint64_t sIdx = tStart; // 起始s在整个T的起始点
    uint64_t gmOffset = sIdx * constInfo_.hSize + hIdx;
    uint32_t nValue = copySeqCnt;
    uint32_t dValue = kBase; // 拷贝的列数kBase
    uint32_t srcDValue = constInfo_.hSize;
    uint32_t dstNzC0Stride = Align(copySeqCnt, NZ_FRACTAL_DIM); // 1行变2行的行方向的偏移，需要16对齐
    CopySingleMatrixNDToNZ(xL1Tensor[xL1Offset], hiddenStatesGm_[gmOffset], nValue, dValue, srcDValue, dstNzC0Stride);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::CopyWeightGmToL1(LocalTensor<HIDDEN_STATES_T> wL1Tensor, uint32_t hIdx,
                                                                uint32_t kBase, uint32_t coffId)
{
    // coffId=0, 搬运左矩阵的数据; coffId=1, 搬运右矩阵的数据
    uint64_t gmOffset = coffId * constInfo_.headDim * constInfo_.hSize +
                        constInfo_.dIdx * constInfo_.dBaseSize * constInfo_.hSize + hIdx;
    uint32_t wkvL1Offset = 0;
    uint32_t wgateL1Offset =
        constInfo_.dBaseSize * BlockElementNum<HIDDEN_STATES_T>(); // wgate与wkv的起始点相隔dBaseSize个32B
    uint32_t nValue = constInfo_.dBaseSize;
    uint32_t dValue = kBase;
    uint32_t srcDValue = constInfo_.hSize;
    uint32_t dstNzC0Stride =
        WEIGHT_MATRIX_NUM * constInfo_.dBaseSize; // 2: wkv和wgate各搬运dBaseSize行, dBaseSize需保证8的倍数
    CopySingleMatrixNDToNZ(wL1Tensor[wkvL1Offset], wkvGm_[gmOffset], nValue, dValue, srcDValue, dstNzC0Stride);
    CopySingleMatrixNDToNZ(wL1Tensor[wgateL1Offset], wgateGm_[gmOffset], nValue, dValue, srcDValue, dstNzC0Stride);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::LoadAToL0(const RunInfo& info, LocalTensor<HIDDEN_STATES_T> aL0Tensor,
                                                         LocalTensor<HIDDEN_STATES_T> xL1Tensor, uint32_t kStart,
                                                         uint32_t kBase, uint32_t mStart, uint32_t mDealSize)
{
    uint32_t mSize = info.dealSeqCnt;

    uint32_t mSizeAlign = Align(mSize, 16U);
    uint32_t xTensorOffset = kStart * mSizeAlign + mStart * BlockElementNum<HIDDEN_STATES_T>();
    uint32_t mDealSizeAlign = Align(mDealSize, 16U);

    LoadData2DParamsV2 loadData2DParamsV2;
    loadData2DParamsV2.mStartPosition = 0;
    loadData2DParamsV2.kStartPosition = 0;
    loadData2DParamsV2.mStep = mDealSizeAlign / 16;
    loadData2DParamsV2.kStep = kBase / BlockElementNum<HIDDEN_STATES_T>();
    loadData2DParamsV2.srcStride = mSizeAlign / 16;
    loadData2DParamsV2.dstStride = loadData2DParamsV2.mStep;
    loadData2DParamsV2.ifTranspose = false;
    LoadData(aL0Tensor, xL1Tensor[xTensorOffset], loadData2DParamsV2);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::LoadBToL0(const RunInfo& info, LocalTensor<HIDDEN_STATES_T> bL0Tensor,
                                                         LocalTensor<HIDDEN_STATES_T> wL1Tensor, uint32_t kStart,
                                                         uint32_t kBase, uint32_t nStart, uint32_t nDealSize)
{
    uint32_t nSize = WEIGHT_MATRIX_NUM * constInfo_.dBaseSize;

    uint32_t nSizeAlign = Align(nSize, 16U);
    uint64_t wTensorOffset = nSizeAlign * kStart + nStart * BlockElementNum<HIDDEN_STATES_T>();
    uint32_t nDealSizeAlign = Align(nDealSize, 16U);

    LoadData2DParamsV2 loadData2DParamsV2;
    loadData2DParamsV2.mStartPosition = 0;
    loadData2DParamsV2.kStartPosition = 0;
    loadData2DParamsV2.mStep = nDealSizeAlign / 16;
    loadData2DParamsV2.kStep = kBase / BlockElementNum<HIDDEN_STATES_T>();
    loadData2DParamsV2.srcStride = nSizeAlign / 16;
    loadData2DParamsV2.dstStride = loadData2DParamsV2.mStep;
    loadData2DParamsV2.ifTranspose = false;
    LoadData(bL0Tensor, wL1Tensor[wTensorOffset], loadData2DParamsV2);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::MatrixMmad(LocalTensor<T> cL0Tensor,
                                                          LocalTensor<HIDDEN_STATES_T> aL0Tensor,
                                                          LocalTensor<HIDDEN_STATES_T> bL0Tensor, uint32_t mActSize,
                                                          uint32_t nDealSize, uint32_t kActSize, bool isInitL0C)
{
    MmadParams mmadParams;
    mmadParams.m = mActSize < 16 ? 16 : mActSize;
    mmadParams.n = nDealSize;
    mmadParams.k = kActSize;
    mmadParams.cmatrixInitVal = isInitL0C;
    mmadParams.cmatrixSource = false;
    Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::CopyOutMm1Res(const RunInfo& info, LocalTensor<T> cL0Tensor,
                                                             uint32_t coffId, uint32_t mStart, uint32_t mDealSize,
                                                             uint32_t nStart, uint32_t nDealSize)
{
    // coffId=0, 存左矩阵的数据; coffId=1, 存右矩阵的数据
    FixpipeParamsV220 fixParams;
    fixParams.mSize = mDealSize;
    fixParams.srcStride = Align(mDealSize, NZ_FRACTAL_DIM); // 需要16对齐
    fixParams.dstStride = constInfo_.headDim;
    fixParams.ndNum = 1;

    uint64_t dbOffset = info.cubeDbIdx * constInfo_.dbSize;
    uint64_t gmOffset =
        constInfo_.dIdx * constInfo_.dBaseSize + coffId * constInfo_.headDim + mStart * fixParams.dstStride + dbOffset;
    uint32_t kvOffset = Align(mDealSize, NZ_FRACTAL_DIM) * nStart;
    uint32_t scoreOffset = Align(mDealSize, NZ_FRACTAL_DIM) *
                           ((nStart + constInfo_.dBaseSize) % (WEIGHT_MATRIX_NUM * constInfo_.dBaseSize));
    if (nStart < constInfo_.dBaseSize) {
        fixParams.nSize = min(constInfo_.dBaseSize - nStart, nDealSize);
        Fixpipe(kvMm1ResGm[gmOffset], cL0Tensor[kvOffset], fixParams);
    }
    if (nStart + nDealSize > constInfo_.dBaseSize) {
        fixParams.nSize = min(nStart + nDealSize - constInfo_.dBaseSize, nDealSize);
        Fixpipe(scoreMm1ResGm[gmOffset], cL0Tensor[scoreOffset], fixParams);
    }
}

template <typename COMP>
__aicore__ inline uint32_t KeyPoolBlockCube<COMP>::GetMSize(const RunInfo& info, uint32_t coffId)
{
    return info.dealSeqCnt;
}

template <typename COMP>
__aicore__ inline void KeyPoolBlockCube<COMP>::ComputeMm1(const RunInfo& info)
{
    static constexpr uint32_t K_L1_BASE = 256;
    static constexpr uint32_t M_L0_BASE = IsSameType<HIDDEN_STATES_T, float>::value ? 64 : 128;
    static constexpr uint32_t K_L0_BASE = 128;
    static constexpr uint32_t N_L0_BASE = IsSameType<HIDDEN_STATES_T, float>::value ? 64 : 128;
    constexpr uint32_t nCoff = 1;

    // hSize为K_SIZE=512的倍数
    uint32_t hStart = info.hStart;
    uint32_t hSize = info.dealKSize;
    uint32_t hIdxStart = (constInfo_.aiCoreIdx % constInfo_.dBasicBlockNum) * K_L1_BASE; // 每组核内的h循环起始不同
    uint32_t kSize = K_L1_BASE;
    for (uint32_t h = 0; h < hSize; h += K_L1_BASE) {
        // h方向错位搬运
        uint32_t hIdx = (h + hIdxStart) % (CeilDivT(hSize, K_L1_BASE) * K_L1_BASE);
        if (hIdx + K_L1_BASE > hSize) {
            kSize = hSize - hIdx;
        } else {
            kSize = K_L1_BASE;
        }
        bool isFirst = (h == 0);
        bool isLast = (h + K_L1_BASE >= hSize);
        WaitFlag<HardEvent::MTE1_MTE2>(X_EVENT0 + xBufId);
        LocalTensor<HIDDEN_STATES_T> xL1Tensor =
            xBufL1.GetWithOffset<HIDDEN_STATES_T>(L1_X_SIZE / sizeof(HIDDEN_STATES_T), xBufId * L1_X_SIZE);
        CopyXGmToL1(info, xL1Tensor, hStart + hIdx, kSize);
        SetFlag<HardEvent::MTE2_MTE1>(X_EVENT0 + xBufId);
        WaitFlag<HardEvent::MTE2_MTE1>(X_EVENT0 + xBufId);
        for (uint32_t i = nCoff; i > 0; i--) {
            // coffId=0, 计算pre数据; coffId=1, 计算cur数据
            uint32_t coffId = i - 1;
            WaitFlag<HardEvent::MTE1_MTE2>(W_EVENT0 + wBufId);
            LocalTensor<HIDDEN_STATES_T> wL1Tensor =
                wBufL1.GetWithOffset<HIDDEN_STATES_T>(L1_W_SIZE / sizeof(HIDDEN_STATES_T), wBufId * L1_W_SIZE);
            CopyWeightGmToL1(wL1Tensor, hStart + hIdx, kSize, coffId);
            SetFlag<HardEvent::MTE2_MTE1>(W_EVENT0 + wBufId);
            WaitFlag<HardEvent::MTE2_MTE1>(W_EVENT0 + wBufId);

            uint32_t mSize = GetMSize(info, coffId);
            uint32_t actMDealSize = M_L0_BASE;
            for (uint32_t mL0 = 0; mL0 < mSize; mL0 += M_L0_BASE) {
                if (mL0 + M_L0_BASE > mSize) {
                    actMDealSize = mSize - mL0;
                }
                uint32_t nDealSize =
                    WEIGHT_MATRIX_NUM * constInfo_.dBaseSize; // 2: wkv和wgate各搬运dBaseSize行, dBaseSize需保证8的倍数
                uint32_t actNDealSize = N_L0_BASE;
                for (uint32_t nL0 = 0; nL0 < nDealSize; nL0 += N_L0_BASE) {
                    if (nL0 + N_L0_BASE > nDealSize) {
                        actNDealSize = nDealSize - nL0;
                    }
                    l0cBufId = (mL0 / M_L0_BASE) * 2 + (nL0 / N_L0_BASE) + coffId;
                    LocalTensor<T> cL0Tensor =
                        tmpBufL0C.GetWithOffset<T>((L0C_PP_SIZE / sizeof(T)), l0cBufId * L0C_PP_SIZE);
                    if (isFirst) {
                        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + l0cBufId);
                    }
                    uint32_t actKDealSize = K_L0_BASE;
                    for (uint32_t kL0 = 0; kL0 < kSize; kL0 += K_L0_BASE) {
                        if (kL0 + K_L0_BASE > kSize) {
                            actKDealSize = kSize - kL0;
                        }
                        WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + l0abBufId);
                        LocalTensor<HIDDEN_STATES_T> aL0Tensor = tmpBufL0A.GetWithOffset<HIDDEN_STATES_T>(
                            L0A_PP_SIZE / sizeof(HIDDEN_STATES_T), l0abBufId * L0A_PP_SIZE);
                        LocalTensor<HIDDEN_STATES_T> bL0Tensor = tmpBufL0B.GetWithOffset<HIDDEN_STATES_T>(
                            L0B_PP_SIZE / sizeof(HIDDEN_STATES_T), l0abBufId * L0B_PP_SIZE);
                        LoadAToL0(info, aL0Tensor, xL1Tensor, kL0, actKDealSize, mL0, actMDealSize);
                        LoadBToL0(info, bL0Tensor, wL1Tensor, kL0, actKDealSize, nL0, actNDealSize);
                        SetFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + l0abBufId);
                        WaitFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + l0abBufId);
                        bool isInitL0C = isFirst && (kL0 == 0);
                        MatrixMmad(cL0Tensor, aL0Tensor, bL0Tensor, actMDealSize, actNDealSize, actKDealSize,
                                   isInitL0C);
                        SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + l0abBufId);
                        l0abBufId = (l0abBufId + 1) % 2;
                    }
                    if (isLast) {
                        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + l0cBufId);
                        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + l0cBufId);
                        CopyOutMm1Res(info, cL0Tensor, coffId, mL0, actMDealSize, nL0, actNDealSize);
                        SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + l0cBufId);
                    }
                }
            }

            SetFlag<HardEvent::MTE1_MTE2>(W_EVENT0 + wBufId);
            wBufId = (wBufId + 1) % 2;
        }
        SetFlag<HardEvent::MTE1_MTE2>(X_EVENT0 + xBufId);
        xBufId = (xBufId + 1) % 2;
    }
}

} // namespace KeyPool

#endif // KEY_POOL_BLOCK_CUBE_H
