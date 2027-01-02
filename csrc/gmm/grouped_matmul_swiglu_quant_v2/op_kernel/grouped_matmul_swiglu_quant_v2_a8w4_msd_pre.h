/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_v2_a8w4_msd_pre.h
 * \brief A8W4 MSD preprocessing kernel: ND fallback and double-buffered 16x512 PreNZ (FRACTAL_NZ)
 */
#ifndef OP_KERNEL_GROUPED_MATMUL_SWIGLU_QUANT_V2_A8W4_MSD_PRE_H
#define OP_KERNEL_GROUPED_MATMUL_SWIGLU_QUANT_V2_A8W4_MSD_PRE_H

#include "grouped_matmul_swiglu_quant_v2_utils.h"
#include "kernel_operator.h"

#ifdef GMM_SWIGLU_QUANT_V2_A8W4_MSD

namespace GroupedMatmulDequantSwigluQuant {
using namespace AscendC;

#define BUFFER_NUM_A8W4_PRE 1
constexpr int TWO = 2;
constexpr int EIGHT = 8;
constexpr size_t LEN_128 = 128; // 16bit operator
constexpr int DATA_BLOCK_SIZE_32 = 32;

constexpr uint32_t PRE_NZ_BUF_TWO = 2U;
constexpr uint32_t PRE_NZ_BASE_M = 16U;
constexpr uint32_t PRE_NZ_BASE_K = 512U;
constexpr uint32_t PRE_NZ_INT4_BLK = 64U;
constexpr int32_t PRE_NZ_MASK_128 = 128;
constexpr size_t PRE_NZ_LEN_128 = 128U;
constexpr uint32_t PRE_NZ_MASK_LEN_BYTES = 256U;
constexpr int PRE_NZ_TWO = 2;

template <CubeFormat aFormat>
class GMMA8W4PreProcess;

template <>
class GMMA8W4PreProcess<CubeFormat::ND> {
public:
    __aicore__ inline GMMA8W4PreProcess() {};
    __aicore__ inline void Init(const GMAddrParams gmAddrParams,
                                const GMMSwigluQuantV2BaseParams* __restrict gmmSwigluQuantV2BaseParamsIN);
    __aicore__ inline void CalculateTaskInfoEachCore(uint32_t& curCoreTaskNum_, uint32_t& curCoreStartOffset_);
    __aicore__ inline void Process(WorkSpaceSplitConfig& workspaceSplitConfig, int64_t workspaceSplitLoopIdx,
                                   TPipe* pipe);
    __aicore__ inline void CustomInitBuffer(TPipe* pipe);

private:
    TQue<QuePosition::VECIN, BUFFER_NUM_A8W4_PRE> vecInQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA1;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA2;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA3;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueue0F;
    TBuf<TPosition::VECCALC> tempBuff;
    const GMMSwigluQuantV2BaseParams* __restrict gmmSwigluQuantV2BaseParams;
    LocalTensor<int8_t> xTensor;
    LocalTensor<half> xHighHalfTensor;
    LocalTensor<half> xLowHalfTensor;
    LocalTensor<half> xLowHalfTensor2;
    LocalTensor<int4b_t> xHighI4Tensor;
    LocalTensor<int4b_t> xLowI4Tensor;
    LocalTensor<int16_t> xLowI16Tensor;

    GlobalTensor<int8_t> xGM;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<int8_t> yGm1;
    GlobalTensor<int8_t> yGm2;

    uint32_t vK{0};
    uint32_t totalM{0};
    uint32_t blockDim{0};
    uint32_t curCoreId{0};
    uint32_t curCoreTaskNum{0};
    uint32_t curCoreStartOffset{0};
    uint32_t groupNum{0};
};

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::ND>::Init(
    const GMAddrParams gmAddrParams, const GMMSwigluQuantV2BaseParams* __restrict gmmSwigluQuantV2BaseParamsIN)
{
    if ASCEND_IS_AIV {
        xGM.SetGlobalBuffer((__gm__ int8_t*)gmAddrParams.xGM);
        yGm1.SetGlobalBuffer((__gm__ int8_t*)gmAddrParams.workSpaceGM);
        yGm2.SetGlobalBuffer((__gm__ int8_t*)gmAddrParams.workSpaceGM + gmAddrParams.workSpaceOffset1);
        gmmSwigluQuantV2BaseParams = gmmSwigluQuantV2BaseParamsIN;
        vK = gmmSwigluQuantV2BaseParams->K;
        groupNum = static_cast<uint32_t>(gmmSwigluQuantV2BaseParams->groupNum);
        blockDim = GetBlockNum() * GetTaskRation();
    }
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::ND>::CustomInitBuffer(TPipe* pipe)
{
    pipe->InitBuffer(vecInQueueX, BUFFER_NUM_A8W4_PRE, vK * sizeof(int8_t));    // K * 1B
    pipe->InitBuffer(vecOutQueueA1, BUFFER_NUM_A8W4_PRE, vK * sizeof(int4b_t)); // K * 0.5B
    pipe->InitBuffer(vecOutQueueA2, BUFFER_NUM_A8W4_PRE, vK * sizeof(int4b_t)); // K * 0.5B
    pipe->InitBuffer(vecOutQueueA3, BUFFER_NUM_A8W4_PRE, vK * SIZE_OF_HALF_2);  // K * 2B
    pipe->InitBuffer(tempBuff, vK * sizeof(float));                             // K * 4B
    constexpr int BUFFER_SIZE_256B = 128 * sizeof(int16_t);
    pipe->InitBuffer(vecOutQueue0F, BUFFER_NUM_A8W4_PRE, BUFFER_SIZE_256B); // 256B
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::ND>::CalculateTaskInfoEachCore(uint32_t& curCoreTaskNum_,
                                                                                    uint32_t& curCoreStartOffset_)
{
    int64_t eachCoreTaskNum = (totalM + blockDim - 1) / blockDim;
    int64_t usedCoreNum = totalM >= blockDim ? blockDim : totalM;
    uint32_t tailCoreIdx = totalM - (eachCoreTaskNum - 1) * usedCoreNum;
    curCoreId = GetBlockIdx();
    curCoreTaskNum_ = curCoreId < tailCoreIdx ? eachCoreTaskNum : eachCoreTaskNum - 1;
    curCoreStartOffset_ =
        curCoreId < tailCoreIdx ? eachCoreTaskNum * curCoreId : ((eachCoreTaskNum - 1) * curCoreId + tailCoreIdx);
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::ND>::Process(WorkSpaceSplitConfig& workspaceSplitConfig,
                                                                  int64_t workspaceSplitLoopIdx, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        if (workspaceSplitLoopIdx >= workspaceSplitConfig.loopCount || workspaceSplitLoopIdx < 0) {
            return;
        }
        totalM = workspaceSplitLoopIdx < workspaceSplitConfig.loopCount - 1 ? workspaceSplitConfig.notLastTaskSize :
                                                                              workspaceSplitConfig.lastLoopTaskSize;
        if (totalM == 0) {
            return;
        }
        CalculateTaskInfoEachCore(curCoreTaskNum, curCoreStartOffset);
        if (curCoreTaskNum == 0) {
            return;
        }
        yGm = (workspaceSplitLoopIdx % 2 == 0 ? yGm1 : yGm2);
        CustomInitBuffer(pipe);
        constexpr int32_t MASK = 128;
        xTensor = vecInQueueX.AllocTensor<int8_t>();
        xHighI4Tensor = vecOutQueueA1.AllocTensor<int4b_t>();
        xLowI4Tensor = vecOutQueueA2.AllocTensor<int4b_t>();
        xHighHalfTensor = vecOutQueueA3.AllocTensor<half>();
        const uint32_t xLowHalfOffset = vK * SIZE_OF_HALF_2;
        xLowHalfTensor = tempBuff.GetWithOffset<half>(xLowHalfOffset, 0);
        xLowHalfTensor2 = tempBuff.GetWithOffset<half>(xLowHalfOffset, xLowHalfOffset);
        xLowI16Tensor = vecOutQueue0F.AllocTensor<int16_t>();

        Duplicate(xLowI16Tensor, static_cast<int16_t>(0x0F0F), MASK);
        PipeBarrier<PIPE_V>();
        const size_t LEN_VK = (vK / 2) / 128;
        const size_t LAST_LEN_VK = (vK % 256) / 2;
        const half ONE_SIXTEENTH = static_cast<half>(0.0625f);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const DataCopyExtParams inParams{1, static_cast<uint32_t>(vK), 0, 0, 0};
        const DataCopyPadExtParams<int8_t> inPadParams{false, 0, 0, 0};
        const DataCopyExtParams outParams{1, static_cast<uint32_t>(vK / TWO), 0, 0, 0};
        for (uint32_t xloop = 0; xloop < curCoreTaskNum; xloop++) {
            uint64_t relStartAddr = (xloop + curCoreStartOffset) * vK;
            uint64_t absStartAddr = workspaceSplitLoopIdx * workspaceSplitConfig.notLastTaskSize * vK + relStartAddr;
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopyPad(xTensor, xGM[absStartAddr], inParams, inPadParams);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(xHighHalfTensor, xTensor, AscendC::RoundMode::CAST_NONE, vK);
            PipeBarrier<PIPE_V>();
            Muls(xHighHalfTensor, xHighHalfTensor, ONE_SIXTEENTH, vK);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            Cast(xHighI4Tensor, xHighHalfTensor, AscendC::RoundMode::CAST_FLOOR, vK);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopyPad(yGm[relStartAddr], xHighI4Tensor.ReinterpretCast<int8_t>(), outParams);

            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
            And(xLowHalfTensor.ReinterpretCast<int16_t>(), xTensor.ReinterpretCast<int16_t>(), xLowI16Tensor, LEN_128,
                LEN_VK, {1, 1, 1, 8, 8, 0});
            if (LAST_LEN_VK > 0) {
                And(xLowHalfTensor[LEN_VK * LEN_128].ReinterpretCast<int16_t>(),
                    xTensor[LEN_VK * LEN_128 * TWO].ReinterpretCast<int16_t>(), xLowI16Tensor, LAST_LEN_VK, 1,
                    {1, 1, 1, 8, 8, 0});
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            Cast(xLowHalfTensor2.ReinterpretCast<half>(), xLowHalfTensor.ReinterpretCast<int8_t>(),
                 AscendC::RoundMode::CAST_NONE, vK);
            PipeBarrier<PIPE_V>();
            const half MINUS_EIGHT = static_cast<half>(-8);
            Adds(xHighHalfTensor, xLowHalfTensor2, MINUS_EIGHT, vK);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            Cast(xLowI4Tensor, xHighHalfTensor.ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, vK);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopyPad(yGm[relStartAddr + vK / TWO], xLowI4Tensor.ReinterpretCast<int8_t>(), outParams);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        vecInQueueX.FreeTensor(xTensor);
        vecOutQueueA1.FreeTensor(xHighI4Tensor);
        vecOutQueueA2.FreeTensor(xLowI4Tensor);
        vecOutQueueA3.FreeTensor(xHighHalfTensor);
        vecOutQueue0F.FreeTensor(xLowI16Tensor);
    }
}

template <>
class GMMA8W4PreProcess<CubeFormat::NZ> {
public:
    __aicore__ inline GMMA8W4PreProcess() {};
    __aicore__ inline void Init(const GMAddrParams gmAddrParams,
                                const GMMSwigluQuantV2BaseParams* __restrict gmmSwigluQuantV2BaseParamsIN);
    __aicore__ inline void Process(WorkSpaceSplitConfig& workspaceSplitConfig, int64_t workspaceSplitLoopIdx,
                                   TPipe* pipe);

private:
    __aicore__ inline void CustomInitBuffer(TPipe* pipe);
    __aicore__ inline void CopyInTile(uint64_t chunkStartRow, uint32_t mIdx, uint32_t kIdx,
                                      uint32_t curVecBaseM, uint32_t curVecBaseK);
    __aicore__ inline void ComputeTile(uint32_t curVecBaseM, uint32_t curVecBaseK);
    __aicore__ inline void CopyOutTile(uint32_t mIdx, uint32_t kIdx, uint32_t curVecBaseM,
                                       uint32_t curVecBaseK, uint32_t mAlign8);

private:
    TQue<QuePosition::VECIN, PRE_NZ_BUF_TWO> vecInQueueX;
    TQue<QuePosition::VECOUT, PRE_NZ_BUF_TWO> vecOutQueue;
    TBuf<TPosition::VECCALC> xHighHalfBuff;
    TBuf<TPosition::VECCALC> xLowHalfBuff;
    TBuf<TPosition::VECCALC> maskBuff;

    LocalTensor<half> xHighHalfTensor;
    LocalTensor<int4b_t> xHighI4Tensor;
    LocalTensor<half> xLowHalfTensor;
    LocalTensor<int16_t> xLowI16Tensor;
    LocalTensor<int4b_t> xLowI4Tensor;
    LocalTensor<int16_t> maskTensor;

    const GMMSwigluQuantV2BaseParams* __restrict gmmSwigluQuantV2BaseParams;

    GlobalTensor<int8_t> xGM;
    GlobalTensor<int4b_t> yGm;
    GlobalTensor<int4b_t> yGm1;
    GlobalTensor<int4b_t> yGm2;

    uint32_t vK{0};
    uint32_t blockDim{0};
    uint32_t curCoreId{0};
};

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::NZ>::Init(
    const GMAddrParams gmAddrParams, const GMMSwigluQuantV2BaseParams* __restrict gmmSwigluQuantV2BaseParamsIN)
{
    if ASCEND_IS_AIV {
        xGM.SetGlobalBuffer((__gm__ int8_t*)gmAddrParams.xGM);
        yGm1.SetGlobalBuffer((__gm__ int4b_t*)gmAddrParams.workSpaceGM);
        yGm2.SetGlobalBuffer((__gm__ int4b_t*)((__gm__ int8_t*)gmAddrParams.workSpaceGM + gmAddrParams.workSpaceOffset1));
        gmmSwigluQuantV2BaseParams = gmmSwigluQuantV2BaseParamsIN;
        vK = static_cast<uint32_t>(gmmSwigluQuantV2BaseParams->K);
        curCoreId = GetBlockIdx();
        blockDim = GetBlockNum() * GetTaskRation();
    }
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::NZ>::CustomInitBuffer(TPipe* pipe)
{
    constexpr uint32_t vecBaseSize = PRE_NZ_BASE_M * PRE_NZ_BASE_K;
    pipe->InitBuffer(vecInQueueX, PRE_NZ_BUF_TWO, vecBaseSize * sizeof(int8_t));      // 2 * 8 KB = 16 KB
    pipe->InitBuffer(vecOutQueue, PRE_NZ_BUF_TWO, vecBaseSize * sizeof(int8_t));      // 2 * (16*512*2*0.5B) = 16 KB
    pipe->InitBuffer(xHighHalfBuff, vecBaseSize * sizeof(half));                      // 16 KB
    pipe->InitBuffer(xLowHalfBuff, vecBaseSize * sizeof(half));                       // 16 KB
    pipe->InitBuffer(maskBuff, PRE_NZ_MASK_LEN_BYTES);                                // 256 B
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::NZ>::CopyInTile(uint64_t chunkStartRow, uint32_t mIdx,
                                                                     uint32_t kIdx, uint32_t curVecBaseM,
                                                                     uint32_t curVecBaseK)
{
    DataCopyExtParams dataCopyParams{
        static_cast<uint16_t>(curVecBaseM),
        static_cast<uint32_t>(curVecBaseK * sizeof(int8_t)),
        static_cast<uint32_t>((vK - curVecBaseK) * sizeof(int8_t)),
        0,
        0};
    DataCopyPadExtParams<int8_t> padParams{false, 0, 0, 0};
    LocalTensor<int8_t> xTensor = vecInQueueX.AllocTensor<int8_t>();
    uint64_t srcOffset = (chunkStartRow + static_cast<uint64_t>(mIdx) * PRE_NZ_BASE_M) * vK +
                         static_cast<uint64_t>(kIdx) * PRE_NZ_BASE_K;
    DataCopyPad(xTensor, xGM[srcOffset], dataCopyParams, padParams);
    vecInQueueX.EnQue(xTensor);
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::NZ>::ComputeTile(uint32_t curVecBaseM, uint32_t curVecBaseK)
{
    LocalTensor<int8_t> xTensor = vecInQueueX.DeQue<int8_t>();
    const uint32_t totalLen = curVecBaseM * curVecBaseK;
    const size_t lenVk = (totalLen / 2U) / PRE_NZ_LEN_128;
    const size_t lastLenVk = (totalLen % PRE_NZ_MASK_LEN_BYTES) / 2U;
    const half oneSixteenth = static_cast<half>(0.0625f);
    const half minusEight = static_cast<half>(-8.0f);

    Cast(xHighHalfTensor, xTensor, AscendC::RoundMode::CAST_NONE, totalLen);
    PipeBarrier<PIPE_V>();
    Muls(xHighHalfTensor, xHighHalfTensor, oneSixteenth, totalLen);
    PipeBarrier<PIPE_V>();
    Cast(xHighI4Tensor, xHighHalfTensor, AscendC::RoundMode::CAST_FLOOR, totalLen);

    if (lenVk > 0) {
        And(xLowI16Tensor, xTensor.ReinterpretCast<int16_t>(), maskTensor, PRE_NZ_LEN_128, lenVk, {1, 1, 1, 8, 8, 0});
    }
    if (lastLenVk > 0) {
        And(xLowI16Tensor[lenVk * PRE_NZ_LEN_128], xTensor[lenVk * PRE_NZ_LEN_128 * PRE_NZ_TWO].ReinterpretCast<int16_t>(),
            maskTensor, lastLenVk, 1, {1, 1, 1, 8, 8, 0});
    }
    PipeBarrier<PIPE_V>();
    vecInQueueX.FreeTensor(xTensor);

    Cast(xLowHalfTensor, xLowI16Tensor.ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE, totalLen);
    PipeBarrier<PIPE_V>();
    Adds(xLowHalfTensor, xLowHalfTensor, minusEight, totalLen);
    PipeBarrier<PIPE_V>();
    Cast(xLowI4Tensor, xLowHalfTensor, AscendC::RoundMode::CAST_NONE, totalLen);
    PipeBarrier<PIPE_V>();

    LocalTensor<int4b_t> tensorOut = vecOutQueue.AllocTensor<int4b_t>();
    const uint32_t loopCnt = curVecBaseK / PRE_NZ_INT4_BLK;
    DataCopyParams packParams{
        static_cast<uint16_t>(curVecBaseM),
        1,
        static_cast<uint16_t>(loopCnt - 1),
        1};
    for (uint32_t i = 0; i < loopCnt; ++i) {
        DataCopy(tensorOut[i * curVecBaseM * 2U * PRE_NZ_INT4_BLK],
                 xHighI4Tensor[i * PRE_NZ_INT4_BLK], packParams);
        DataCopy(tensorOut[PRE_NZ_INT4_BLK + i * curVecBaseM * 2U * PRE_NZ_INT4_BLK],
                 xLowI4Tensor[i * PRE_NZ_INT4_BLK], packParams);
    }
    vecOutQueue.EnQue(tensorOut);
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::NZ>::CopyOutTile(uint32_t mIdx, uint32_t kIdx,
                                                                      uint32_t curVecBaseM, uint32_t curVecBaseK,
                                                                      uint32_t mAlign8)
{
    LocalTensor<int4b_t> tensorOut = vecOutQueue.DeQue<int4b_t>();
    uint64_t baseOffset =
        static_cast<uint64_t>(mIdx) * PRE_NZ_BASE_M * PRE_NZ_INT4_BLK * 2U +
        static_cast<uint64_t>(kIdx) * PRE_NZ_BASE_K * mAlign8 * 2U;
    DataCopyExtParams dataCopyParams{
        static_cast<uint16_t>(curVecBaseK / PRE_NZ_INT4_BLK),
        static_cast<uint32_t>(curVecBaseM * PRE_NZ_INT4_BLK),
        0,
        static_cast<uint32_t>((mAlign8 - curVecBaseM) * 2U * 32U),
        0};
    DataCopyPad(yGm[baseOffset], tensorOut, dataCopyParams);
    vecOutQueue.FreeTensor(tensorOut);
}

__aicore__ inline void GMMA8W4PreProcess<CubeFormat::NZ>::Process(WorkSpaceSplitConfig& workspaceSplitConfig,
                                                                  int64_t workspaceSplitLoopIdx, TPipe* pipe)
{
    if ASCEND_IS_AIV {
        if (workspaceSplitLoopIdx >= workspaceSplitConfig.loopCount || workspaceSplitLoopIdx < 0) {
            return;
        }
        uint32_t totalM = static_cast<uint32_t>(
            workspaceSplitLoopIdx < workspaceSplitConfig.loopCount - 1
                ? workspaceSplitConfig.notLastTaskSize
                : workspaceSplitConfig.lastLoopTaskSize);
        if (totalM == 0) {
            return;
        }
        const uint32_t mDim = Ceil(totalM, PRE_NZ_BASE_M);
        const uint32_t kDim = Ceil(vK, PRE_NZ_BASE_K);
        const uint32_t totalTaskNum = mDim * kDim;
        if (curCoreId >= totalTaskNum) {
            return;
        }
        yGm = (workspaceSplitLoopIdx % 2 == 0 ? yGm1 : yGm2);
        CustomInitBuffer(pipe);

        xHighHalfTensor = xHighHalfBuff.Get<half>();
        xHighI4Tensor = xHighHalfBuff.Get<int4b_t>();
        xLowHalfTensor = xLowHalfBuff.Get<half>();
        xLowI16Tensor = xLowHalfBuff.GetWithOffset<int16_t>(PRE_NZ_BASE_M * PRE_NZ_BASE_K / 2U,
                                                            PRE_NZ_BASE_M * PRE_NZ_BASE_K);
        xLowI4Tensor = xLowHalfBuff.Get<int4b_t>();
        maskTensor = maskBuff.Get<int16_t>();
        Duplicate(maskTensor, static_cast<int16_t>(0x0F0F), PRE_NZ_MASK_128);
        PipeBarrier<PIPE_V>();

        const uint64_t chunkStartRow =
            static_cast<uint64_t>(workspaceSplitLoopIdx) * static_cast<uint64_t>(workspaceSplitConfig.notLastTaskSize);
        const uint32_t mAlign8 = AlignUp<8>(totalM);

        for (uint32_t taskIdx = curCoreId; taskIdx < totalTaskNum; taskIdx += blockDim) {
            uint32_t mIdx = taskIdx / kDim;
            uint32_t kIdx = taskIdx % kDim;
            uint32_t curVecBaseM = (mIdx + 1 == mDim) ? (totalM - mIdx * PRE_NZ_BASE_M) : PRE_NZ_BASE_M;
            uint32_t curVecBaseK = (kIdx + 1 == kDim) ? (vK - kIdx * PRE_NZ_BASE_K) : PRE_NZ_BASE_K;
            CopyInTile(chunkStartRow, mIdx, kIdx, curVecBaseM, curVecBaseK);
            ComputeTile(curVecBaseM, curVecBaseK);
            CopyOutTile(mIdx, kIdx, curVecBaseM, curVecBaseK, mAlign8);
        }
    }
}

} // namespace GroupedMatmulDequantSwigluQuant
#endif // GMM_SWIGLU_QUANT_V2_A8W4_MSD
#endif // OP_KERNEL_GROUPED_MATMUL_SWIGLU_QUANT_V2_A8W4_MSD_PRE_H
