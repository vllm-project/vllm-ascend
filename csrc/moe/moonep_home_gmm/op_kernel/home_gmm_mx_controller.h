/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Adapted controller from the installed CANN grouped_matmul implementation.
// Only scheduling/address setup changes: raw pointers instead of TensorList
// descriptors and an explicit expert range. The CANN MXFP basic block, scale
// interpretation, FP32 accumulation and BF16 output conversion are retained.
// Unselected groups still advance X/Y/scale offsets using device counts.
#ifndef MOONEP_HOME_GMM_MX_CONTROLLER_H
#define MOONEP_HOME_GMM_MX_CONTROLLER_H

#include "arch35/weight_quant_basic_block/weight_quant_vcv_basic_block_base.h"
#include "arch35/grouped_matmul_tiling_data_apt.h"

using WeightQuantBatchMatmulV2::Arch35::A_B_BALANCE_FACTOR;
using WeightQuantBatchMatmulV2::Arch35::A_L1_MAX_SIZE_WITH_BIAS_QUANT;
using WeightQuantBatchMatmulV2::Arch35::BASIC_BLOCK_PROCESS_NUM;
using WeightQuantBatchMatmulV2::Arch35::BasicBlockControlParam;
using WeightQuantBatchMatmulV2::Arch35::BasicBlockOffsetParam;
using WeightQuantBatchMatmulV2::Arch35::CeilDivide;
using WeightQuantBatchMatmulV2::Arch35::DOUBLE_BUFFER_NUM;
using WeightQuantBatchMatmulV2::Arch35::GetKBUnit;
using WeightQuantBatchMatmulV2::Arch35::GMM_CACHE_LINE_4BIT_SIZE;
using WeightQuantBatchMatmulV2::Arch35::GMM_CACHE_LINE_SIZE;
using WeightQuantBatchMatmulV2::Arch35::IsMxA8W4;
using WeightQuantBatchMatmulV2::Arch35::MX_A8W4_A_L1_RESERVED_KB;
using WeightQuantBatchMatmulV2::Arch35::PREFETCH_A_MAX_M_SIZE;
using WeightQuantBatchMatmulV2::Arch35::QUADRUPLE_BUFFER_NUM;
using WeightQuantBatchMatmulV2::Arch35::QuantType;
using WeightQuantBatchMatmulV2::Arch35::SCALE_FACTOR_B_BIT;
using WeightQuantBatchMatmulV2::Arch35::VecAntiQuantConfig;
using WeightQuantBatchMatmulV2::Arch35::WeightQuantVcvMatmulBasicBlockBaseClass;
using WeightQuantBatchMatmulV2::Arch35::WqmmConfig;
using GMMWeightQuantParam = GroupedMatmulTilingData::GMMWeightQuantParam;

namespace GROUPED_MATMUL {
#define GMM_WQ_BASIC_BLOCK_TEMPLATE_CLASS                                                                              \
    template <typename xType0, typename wType0, typename antiQuantScaleType0, typename scaleType0,                     \
              typename perTokenScaleType0, typename biasType0, typename yType0, const WqmmConfig &wqmmConfig0,         \
              const VecAntiQuantConfig &vecConfig0>                                                                    \
    class
#define GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM                                                                       \
    template <typename xType, typename wType, typename antiQuantScaleType, typename scaleType,                         \
              typename perTokenScaleType, typename biasType, typename yType,                                           \
              GMM_WQ_BASIC_BLOCK_TEMPLATE_CLASS BasicBlock, const WqmmConfig &wqmmConfig,                              \
              const VecAntiQuantConfig &vecConfig, bool isSingleMultiSingle>

#define GMM_WQ_RESPLIT_CONTROLLER_CLASS                                                                                \
    MoonepHomeGmmMxController<xType, wType, antiQuantScaleType, scaleType, perTokenScaleType, biasType, yType,   \
                                    BasicBlock, wqmmConfig, vecConfig, isSingleMultiSingle>

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
class MoonepHomeGmmMxController {
public:
    __aicore__ inline MoonepHomeGmmMxController(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR antiquantScale,
                                GM_ADDR antiquantOffset, GM_ADDR bias, GM_ADDR groupList, GM_ADDR perTokenScale,
                                GM_ADDR y, const GMMWeightQuantParam *__restrict baseTiling,
                                const TCubeTiling *__restrict mmTiling, GM_ADDR tiling, TPipe *tPipe, uint32_t expertBegin, uint32_t expertEnd);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitOffsetParam(BasicBlockOffsetParam offsetParam[BASIC_BLOCK_PROCESS_NUM]);
    __aicore__ inline void SplitNByMultiCore(BasicBlockOffsetParam offsetParam[BASIC_BLOCK_PROCESS_NUM],
                                             BasicBlockControlParam &ctrlParam, uint64_t basicBlockCount,
                                             uint64_t basicBlockSize);
    __aicore__ inline uint64_t GetSplitValueFromGroupList(uint64_t groupIdx);
    __aicore__ inline void UpdateGmAddr(uint64_t groupIdx, uint64_t mSize, uint64_t kSize, uint64_t nSize);
    __aicore__ inline void PrefetchA(uint64_t mSize, uint64_t kSize);
    __aicore__ inline uint64_t GetSwitchedProcessId(const BasicBlockControlParam &ctrlParam);

    const GMMWeightQuantParam *gmmBaseTiling_;
    const TCubeTiling *mmTiling_;

    __gm__ xType *xGm_;
    __gm__ wType *weightGm_;
    __gm__ antiQuantScaleType *antiquantScaleGm_;
    __gm__ xType *antiquantOffsetGm_;
    __gm__ biasType *biasGm_;
    __gm__ yType *yGm_;
    __gm__ perTokenScaleType *perTokenScaleGm_;
    __gm__ scaleType *scaleGm_;
    GM_ADDR weightTensorPtr_;
    GM_ADDR antiquantScaleTensorPtr_;
    GM_ADDR biasTensorPtr_;
    GlobalTensor<int64_t> groupListGm_;
    BasicBlock<xType, wType, antiQuantScaleType, scaleType, perTokenScaleType, biasType, yType, wqmmConfig, vecConfig>
        basicBlock_;

    uint64_t preOffset_ = 0;
    uint32_t expertBegin_ = 0;
    uint32_t expertEnd_ = 0;
    static constexpr uint64_t MX_A8W4_L1_K_CONFIG_256 = 256;
    static constexpr uint64_t MX_A8W4_L1_K_CONFIG_512 = 512;
    static constexpr uint64_t MX_A8W4_L1_K_DYNAMIC_CONFIG_N_THRESHOLD = 128;
    static constexpr uint64_t mxA8W4L1KDynamicConfigMThreshold_ =
        (MX_A8W4_A_L1_RESERVED_KB * GetKBUnit<xType>() / MX_A8W4_L1_K_CONFIG_512 / BLOCK_CUBE) * BLOCK_CUBE;
};

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline void
GMM_WQ_RESPLIT_CONTROLLER_CLASS::Init(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR antiquantScale,
                                      GM_ADDR antiquantOffset, GM_ADDR bias, GM_ADDR groupList, GM_ADDR perTokenScale,
                                      GM_ADDR y, const GMMWeightQuantParam *__restrict baseTiling,
                                      const TCubeTiling *__restrict mmTiling, GM_ADDR tiling, TPipe *tPipe, uint32_t expertBegin, uint32_t expertEnd)
{
    expertBegin_ = expertBegin;
    expertEnd_ = expertEnd;
    gmmBaseTiling_ = baseTiling;

    mmTiling_ = mmTiling;

    xGm_ = reinterpret_cast<__gm__ xType *>(x);
    weightTensorPtr_ = weight;
    antiquantScaleTensorPtr_ = antiquantScale;
    biasTensorPtr_ = bias;
    weightGm_ = reinterpret_cast<__gm__ wType *>(weight);
    antiquantScaleGm_ = reinterpret_cast<__gm__ antiQuantScaleType *>(antiquantScale);
    antiquantOffsetGm_ = reinterpret_cast<__gm__ xType *>(antiquantOffset);
    biasGm_ = reinterpret_cast<__gm__ biasType *>(bias);
    scaleGm_ = reinterpret_cast<__gm__ scaleType *>(scale);
    perTokenScaleGm_ = reinterpret_cast<__gm__ perTokenScaleType *>(perTokenScale);
    yGm_ = reinterpret_cast<__gm__ yType *>(y);
    if (groupList != nullptr) {
        groupListGm_.SetGlobalBuffer((__gm__ int64_t *)groupList);
    }
    // Defer prefetch until Process knows which groups are active.
    basicBlock_.Init(gmmBaseTiling_->hasBias, gmmBaseTiling_->groupSize, 0, mmTiling_, tPipe);
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline void GMM_WQ_RESPLIT_CONTROLLER_CLASS::Process()
{
    uint32_t cubeBlockIdx = GetBlockIdx();
    if ASCEND_IS_AIV {
        cubeBlockIdx = cubeBlockIdx >> 1;
    }

    BasicBlockOffsetParam offsetParam[BASIC_BLOCK_PROCESS_NUM]{};
    InitOffsetParam(offsetParam);

    bool isCacheLineUnaligned = offsetParam[0].kSize % GMM_CACHE_LINE_SIZE != 0;
    if constexpr (IsSameType<wType, int4b_t>::value || IsSameType<wType, fp4x2_e2m1_t>::value ||
                  IsSameType<wType, fp4x2_e1m2_t>::value) {
        isCacheLineUnaligned = offsetParam[0].kSize % GMM_CACHE_LINE_4BIT_SIZE != 0;
    }

    BasicBlockControlParam ctrlParam{};
    ctrlParam.processId = 0;
    for (uint32_t groupIdx = 0, startBasicBlockId = 0; groupIdx < gmmBaseTiling_->groupNum; ++groupIdx) {
        ctrlParam.mSize = GetSplitValueFromGroupList(groupIdx);
        // Advance all device-side group offsets, but never read an unselected
        // expert's weight/scale payload or write its output rows.
        if (groupIdx >= expertBegin_ && groupIdx < expertEnd_ &&
            ctrlParam.mSize > 0 && offsetParam[ctrlParam.processId].nSize > 0) {
            uint64_t mBlkNum = CeilDivide(ctrlParam.mSize, static_cast<uint64_t>(mmTiling_->baseM));
            ctrlParam.mL1Size = CeilDivide(ctrlParam.mSize, mBlkNum);
            basicBlock_.UpdateGlobalAddr(xGm_, weightGm_, antiquantScaleGm_, antiquantOffsetGm_, scaleGm_,
                                         perTokenScaleGm_, biasGm_, yGm_, mmTiling_->isBias,
                                         ctrlParam.mL1Size < ctrlParam.mSize || isCacheLineUnaligned);
            PrefetchA(ctrlParam.mSize, offsetParam[0].kSize);
            ctrlParam.curBasicBlockId =
                cubeBlockIdx >= startBasicBlockId ? cubeBlockIdx : cubeBlockIdx + gmmBaseTiling_->coreNum;
            ctrlParam.basicBlockLimit = startBasicBlockId;
            for (ctrlParam.mOffset = 0; ctrlParam.mOffset < ctrlParam.mSize; ctrlParam.mOffset += ctrlParam.mL1Size) {
                ctrlParam.nOffset = 0;

                SplitNByMultiCore(offsetParam, ctrlParam, gmmBaseTiling_->mainBlockCount,
                                  gmmBaseTiling_->mainBlockSize);
                ctrlParam.basicBlockLimit += gmmBaseTiling_->mainBlockCount;

                SplitNByMultiCore(offsetParam, ctrlParam, gmmBaseTiling_->firstTailBlockCount,
                                  gmmBaseTiling_->firstTailBlockSize);
                ctrlParam.basicBlockLimit += gmmBaseTiling_->firstTailBlockCount;

                SplitNByMultiCore(offsetParam, ctrlParam, gmmBaseTiling_->secondTailBlockCount,
                                  gmmBaseTiling_->secondTailBlockSize);
                ctrlParam.basicBlockLimit += gmmBaseTiling_->secondTailBlockCount;
            }
            startBasicBlockId = ctrlParam.basicBlockLimit % gmmBaseTiling_->coreNum;
        }
        UpdateGmAddr(groupIdx, ctrlParam.mSize, offsetParam[0].kSize, offsetParam[0].nSize);
    }

    basicBlock_.End(offsetParam[GetSwitchedProcessId(ctrlParam)]);
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline void
GMM_WQ_RESPLIT_CONTROLLER_CLASS::InitOffsetParam(BasicBlockOffsetParam offsetParam[BASIC_BLOCK_PROCESS_NUM])
{
    offsetParam[0].kbL1Size = mmTiling_->baseK * mmTiling_->stepKb;
    offsetParam[0].kaL1Size = offsetParam[0].kbL1Size;
    offsetParam[0].kSize = gmmBaseTiling_->kSize;
    offsetParam[0].nSize = gmmBaseTiling_->nSize;
    offsetParam[0].kAlign = CeilAlign(gmmBaseTiling_->kSize, static_cast<uint64_t>(BLOCK_CUBE));
    offsetParam[1].kbL1Size = mmTiling_->baseK * mmTiling_->stepKb;
    offsetParam[1].kaL1Size = offsetParam[0].kbL1Size;
    offsetParam[1].kSize = offsetParam[0].kSize;
    offsetParam[1].nSize = offsetParam[0].nSize;
    offsetParam[1].kAlign = offsetParam[0].kAlign;

    if constexpr (IsMxA8W4<xType, wqmmConfig.antiQuantType>()) {
        offsetParam[0].nAlign = CeilAlign(gmmBaseTiling_->nSize, static_cast<uint64_t>(BLOCK_CUBE));
        offsetParam[1].nAlign = offsetParam[0].nAlign;
    }
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline void
GMM_WQ_RESPLIT_CONTROLLER_CLASS::SplitNByMultiCore(BasicBlockOffsetParam offsetParam[BASIC_BLOCK_PROCESS_NUM],
                                                   BasicBlockControlParam &ctrlParam, uint64_t basicBlockCount,
                                                   uint64_t basicBlockSize)
{
    for (; ctrlParam.curBasicBlockId < ctrlParam.basicBlockLimit + basicBlockCount;
         ctrlParam.curBasicBlockId += gmmBaseTiling_->coreNum) {
        offsetParam[ctrlParam.processId].mSize = ctrlParam.mSize;
        offsetParam[ctrlParam.processId].mOffset = ctrlParam.mOffset;
        offsetParam[ctrlParam.processId].mL1Size = ctrlParam.mOffset + ctrlParam.mL1Size > ctrlParam.mSize ?
                                                       ctrlParam.mSize - ctrlParam.mOffset :
                                                       ctrlParam.mL1Size;
        offsetParam[ctrlParam.processId].nOffset =
            ctrlParam.nOffset +
            ((ctrlParam.curBasicBlockId - ctrlParam.basicBlockLimit) % basicBlockCount) * basicBlockSize;
        offsetParam[ctrlParam.processId].nL1Size =
            offsetParam[ctrlParam.processId].nOffset + basicBlockSize > gmmBaseTiling_->nSize ?
                gmmBaseTiling_->nSize - offsetParam[ctrlParam.processId].nOffset :
                basicBlockSize;
        offsetParam[ctrlParam.processId].yGmAddr = reinterpret_cast<GM_ADDR>(yGm_);
        if constexpr (IsMxA8W4<xType, wqmmConfig.antiQuantType>()) {
            // Choose the MXA8W4 K tile at runtime for the current M and N block.
            offsetParam[ctrlParam.processId].kbL1Size =
                (offsetParam[ctrlParam.processId].mL1Size <= mxA8W4L1KDynamicConfigMThreshold_ &&
                 offsetParam[ctrlParam.processId].nL1Size <= MX_A8W4_L1_K_DYNAMIC_CONFIG_N_THRESHOLD) ?
                    MX_A8W4_L1_K_CONFIG_512 :
                    MX_A8W4_L1_K_CONFIG_256;
            uint64_t mL1Align = CeilAlign(offsetParam[ctrlParam.processId].mL1Size, BLOCK_CUBE);
            // Account for the different transfer rates of ND2NZ for A and MOVE_ALIGN for B.
            uint64_t kaDepth = CeilDivide(offsetParam[ctrlParam.processId].nL1Size, mL1Align * A_B_BALANCE_FACTOR);
            uint64_t aL1Size = MX_A8W4_A_L1_RESERVED_KB * GetKBUnit<xType>();
            uint64_t maxKaDepth = aL1Size / (mL1Align * offsetParam[ctrlParam.processId].kbL1Size);
            if (kaDepth > maxKaDepth) {
                kaDepth = maxKaDepth;
            }
            offsetParam[ctrlParam.processId].kaL1Size = kaDepth * offsetParam[ctrlParam.processId].kbL1Size;
        }
        basicBlock_.ComputeBasicBlock(offsetParam[ctrlParam.processId], offsetParam[GetSwitchedProcessId(ctrlParam)]);
        ctrlParam.processId = GetSwitchedProcessId(ctrlParam);
    }
    ctrlParam.nOffset += basicBlockSize * basicBlockCount;
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline void GMM_WQ_RESPLIT_CONTROLLER_CLASS::UpdateGmAddr(uint64_t groupIdx, uint64_t mSize, uint64_t kSize,
                                                                     uint64_t nSize)
{
    xGm_ += mSize * kSize;
    if constexpr (isSingleMultiSingle) {
        uint64_t nextGroupIdx = groupIdx + 1;
        if (nextGroupIdx < gmmBaseTiling_->groupNum) {
            weightGm_ = GetTensorAddr<wType>(nextGroupIdx, weightTensorPtr_);
            antiquantScaleGm_ = GetTensorAddr<antiQuantScaleType>(nextGroupIdx, antiquantScaleTensorPtr_);
            if (gmmBaseTiling_->hasBias != 0) {
                biasGm_ = GetTensorAddr<biasType>(nextGroupIdx, biasTensorPtr_);
            }
        }
    } else {
        if constexpr (IsSameType<wType, int4b_t>::value || IsSameType<wType, fp4x2_e2m1_t>::value ||
                      IsSameType<wType, fp4x2_e1m2_t>::value) {
            weightGm_ += (nSize * kSize) >> 1;
        } else {
            weightGm_ += nSize * kSize;
        }

        if constexpr (wqmmConfig.antiQuantType == QuantType::PER_GROUP || wqmmConfig.antiQuantType == QuantType::MX) {
            antiquantScaleGm_ += nSize * CeilDivide(kSize, static_cast<uint64_t>(gmmBaseTiling_->groupSize));
            antiquantOffsetGm_ += nSize * CeilDivide(kSize, static_cast<uint64_t>(gmmBaseTiling_->groupSize));
        } else {
            antiquantScaleGm_ += nSize;
            antiquantOffsetGm_ += nSize;
        }

        scaleGm_ += nSize;
        biasGm_ += nSize;
    }

    if constexpr (IsMxA8W4<xType, wqmmConfig.antiQuantType>()) {
        perTokenScaleGm_ += mSize * CeilDivide(kSize, static_cast<uint64_t>(gmmBaseTiling_->groupSize));
    } else {
        perTokenScaleGm_ += mSize;
    }

    yGm_ += mSize * nSize;
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline void GMM_WQ_RESPLIT_CONTROLLER_CLASS::PrefetchA(uint64_t mSize, uint64_t kSize)
{
    if ASCEND_IS_AIV {
        return;
    }
    if constexpr (IsMxA8W4<xType, wqmmConfig.antiQuantType>()) {
        return;
    }
    uint64_t aSize = mSize * kSize * sizeof(xType);
    constexpr static uint64_t MAX_L1_PREFETCH_SIZE = A_L1_MAX_SIZE_WITH_BIAS_QUANT;
    if (mSize <= PREFETCH_A_MAX_M_SIZE &&
        aSize <= static_cast<uint64_t>(gmmBaseTiling_->cubeNumBlocksN) * MAX_L1_PREFETCH_SIZE &&
        (gmmBaseTiling_->coreNum % gmmBaseTiling_->cubeNumBlocksN == 0)) {
        uint64_t aPrefetchSize =
            CeilAlign(CeilDivide(mSize * kSize, static_cast<uint64_t>(gmmBaseTiling_->cubeNumBlocksN)),
                      GMM_CACHE_LINE_SIZE / sizeof(xType));
        basicBlock_.PrefetchA(aPrefetchSize, mSize * kSize);
    }
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline uint64_t GMM_WQ_RESPLIT_CONTROLLER_CLASS::GetSplitValueFromGroupList(uint64_t groupIdx)
{
    uint64_t splitValue = 0;
    if (likely(gmmBaseTiling_->groupType != -1)) {
        if (gmmBaseTiling_->groupListType == 0) {
            uint64_t offset = static_cast<uint64_t>(groupListGm_.GetValue(groupIdx));
            splitValue = offset - preOffset_;
            preOffset_ = offset;
        } else {
            splitValue = static_cast<uint64_t>(groupListGm_.GetValue(groupIdx));
        }
    }
    return splitValue;
}

GMM_WQ_RESPLIT_CONTROLLER_TEMPLATE_PARAM
__aicore__ inline uint64_t
GMM_WQ_RESPLIT_CONTROLLER_CLASS::GetSwitchedProcessId(const BasicBlockControlParam &ctrlParam)
{
    // VCV alternates between two buffers. VC keeps the current buffer.
    if constexpr (std::is_base_of_v<WeightQuantVcvMatmulBasicBlockBaseClass,
                                    BasicBlock<xType, wType, antiQuantScaleType, scaleType, perTokenScaleType, biasType,
                                               yType, wqmmConfig, vecConfig>>) {
        return 1 - ctrlParam.processId;
    } else {
        return ctrlParam.processId;
    }
}

} // namespace GROUPED_MATMUL

#endif // MOONEP_HOME_GMM_MX_CONTROLLER_H
