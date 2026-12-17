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
 * \file gmm_swiglu_oai_mx_quant_tensor_api_kernel.h
 * \brief Shared TensorApi entry point for GmmSwigluOaiMxQuant MXFP4/MXFP8 scenarios.
 *        Assembles Blaze
 * BlockMmad + Blaze Epilogue + Blaze Scheduler + MIX Kernel.
 */

#ifndef VLLM_ASCEND_GMM_SWIGLU_OAI_MX_QUANT_TENSOR_API_KERNEL_H
#define VLLM_ASCEND_GMM_SWIGLU_OAI_MX_QUANT_TENSOR_API_KERNEL_H

#include "kernel_tiling/kernel_tiling.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "blaze/gemm/block/block_mmad_qgmm_mx.h"
#include "blaze/gemm/block/block_scheduler_gmm_swat_with_tail_split.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/kernel/kernel_qgmm_swiglu_mx.h"
#include "../gmm_swiglu_oai_mx_quant_utils_kernel.h"
#include "gmm_swiglu_oai_mx_quant_epilogue.h"
#include "gmm_swiglu_oai_mx_quant_tiling_data.h"

namespace GmmSwigluOaiMxQuantTensorApi {

__aicore__ inline void ZeroPaddingScale(GM_ADDR groupList, GM_ADDR yScale, int64_t m, int64_t n,
                                        uint32_t groupNum, uint8_t groupListType)
{
    if ASCEND_IS_AIC {
        return;
    }
    if (groupNum == 0 || m <= 0) {
        return;
    }

    const auto* groups = reinterpret_cast<__gm__ int64_t*>(groupList);
    int64_t validRows = 0;
    if (groupListType == 0) {
        validRows = groups[groupNum - 1];
    } else {
        for (uint32_t group = 0; group < groupNum; ++group) {
            const int64_t count = groups[group];
            if (count < 0 || count > m - validRows) {
                return;
            }
            validRows += count;
        }
    }
    if (validRows < 0 || validRows >= m) {
        return;
    }

    // N contains both gate and up. Each 64 output values have two E8M0 bytes.
    const uint64_t scalePairsPerRow = n / (2 * ::Blaze::Gemm::MXFP_DIVISOR_SIZE);
    const uint64_t tailPairs = (m - validRows) * scalePairsPerRow;
    const uint64_t vectorCores = AscendC::GetBlockNum() * AscendC::GetTaskRation();
    constexpr uint64_t pairsPerBlock = AscendC::ONE_BLK_SIZE / sizeof(uint16_t);
    const uint64_t pairsPerCore = ::Blaze::Gemm::CeilAlign(
        ::Blaze::Gemm::CeilDiv(tailPairs, vectorCores), pairsPerBlock);
    const uint64_t start = AscendC::GetBlockIdx() * pairsPerCore;
    if (start >= tailPairs) {
        return;
    }
    const uint64_t remaining = tailPairs - start;
    const uint64_t count = remaining < pairsPerCore ? remaining : pairsPerCore;
    AscendC::GlobalTensor<uint16_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(yScale) + validRows * scalePairsPerRow + start);

    // Reuse the epilogue's post-Fixpipe output UB region after its destructor has drained MTE3 copies.
    constexpr uint32_t zeroBufferUbOffset =
        Constant::SWIGLU_HALF_COUNT * Constant::MAX_SINGLE_MN * sizeof(float);
    constexpr uint32_t zeroBufferPairs = 2048;
    AscendC::LocalTensor<uint16_t> zeros(AscendC::TPosition::VECOUT, zeroBufferUbOffset, zeroBufferPairs);
    AscendC::Duplicate(zeros, static_cast<uint16_t>(0), zeroBufferPairs);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);

    // Copy the exact byte range even when a padding row starts inside a 32-byte block.
    for (uint64_t offset = 0; offset < count; offset += zeroBufferPairs) {
        const uint64_t left = count - offset;
        const auto bytes = static_cast<uint32_t>(
            (left < zeroBufferPairs ? left : zeroBufferPairs) * sizeof(uint16_t));
        const AscendC::DataCopyExtParams copy{1, bytes, 0, 0, 0};
        AscendC::DataCopyPad(dst[offset], zeros, copy);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
}

} // namespace GmmSwigluOaiMxQuantTensorApi

template <typename layoutA, typename layoutB, bool EnableSwigluAttrs = false>
__aicore__ inline void GmmSwigluOaiMxQuantTensorApiKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale,
                                                          GM_ADDR xScale, GM_ADDR weightAssistanceMatrix,
                                                          GM_ADDR smoothScale, GM_ADDR groupList, GM_ADDR y,
                                                          GM_ADDR yScale, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)weightAssistanceMatrix;
    (void)smoothScale;
    (void)workspace;

    GET_TILING_DATA_WITH_STRUCT(GmmSwigluOaiMxQuantTensorApi::GmmSwigluOaiMxQuantTilingData, tilingData, tiling);
    const auto& gmmQuantParams_ = tilingData.gmmQuantParams;
    const auto& mmTilingData_ = tilingData.mmTilingData;

    using AType = DTYPE_X;
    using BType = DTYPE_WEIGHT;
    using CType = DTYPE_Y;
    using C1Type = float;
    using BiasType = float;
    using LayoutA = layoutA;
    using LayoutB = layoutB;
    using LayoutC = asc::te::nd_ext_layout_ptn;  // codespell:ignore te
    using LayoutC1 = asc::te::nd_ext_layout_ptn;  // codespell:ignore te
    using LayoutBias = asc::te::nd_ext_layout_ptn;  // codespell:ignore te
    using weightscaleType = AscendC::fp8_e8m0_t;

    using ProblemShape = asc::te::shape<int64_t, int64_t, int64_t, int64_t>;  // codespell:ignore te

    using BlockMmadPolicy = Blaze::Gemm::GroupedMatmulWithScaleMx<0, false, Blaze::Gemm::KernelGmmSwiGluMixMx>;
    using SwigluBlockMmad = Blaze::Gemm::Block::BlockMmad<BlockMmadPolicy, AType, LayoutA, BType, LayoutB, C1Type,
                                                          LayoutC1, BiasType, LayoutBias>;

    using BlockEpilogue = GmmSwigluOaiMxQuantTensorApi::GmmSwigluOaiMxQuantEpilogue<
        CType, C1Type, weightscaleType, EnableSwigluAttrs && AscendC::IsSameType<CType, bfloat16_t>::value>;

    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerGmmSwatWithTailSplit;

    using SwigluKernel =
        Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, SwigluBlockMmad, BlockEpilogue, BlockScheduler>;

    using Params = typename SwigluKernel::Params;
    using GMMTiling = typename SwigluKernel::GMMTiling;
    using BlockMmadAddressParams = typename SwigluBlockMmad::Params;

    const uint8_t singleW = gmmQuantParams_.singleW;
    GMMTiling gmmParams{static_cast<uint32_t>(gmmQuantParams_.groupNum),
                        static_cast<int64_t>(mmTilingData_.m),
                        static_cast<int64_t>(mmTilingData_.n),
                        static_cast<int64_t>(mmTilingData_.k),
                        static_cast<uint32_t>(mmTilingData_.baseM),
                        static_cast<uint32_t>(mmTilingData_.baseN),
                        static_cast<uint32_t>(mmTilingData_.baseK),
                        static_cast<uint32_t>(mmTilingData_.kAL1),
                        static_cast<uint32_t>(mmTilingData_.kBL1),
                        static_cast<uint32_t>(mmTilingData_.scaleKAL1),
                        static_cast<uint32_t>(mmTilingData_.scaleKBL1),
                        static_cast<uint8_t>(mmTilingData_.dbL0C),
                        static_cast<int8_t>(gmmQuantParams_.groupType),
                        static_cast<uint8_t>(gmmQuantParams_.groupListType),
                        singleW};

    GM_ADDR aDataAddr = x;
    GM_ADDR scaleADataAddr = xScale;
    GM_ADDR yDataAddr = y;
    GM_ADDR yScaleDataAddr = yScale;

    GM_ADDR bDataAddr =
        singleW == 1 ? reinterpret_cast<GM_ADDR>(GmmSwigluOaiMxQuantUtils::GetTensorAddr<BType>(0, weight)) :
                       weight;
    GM_ADDR scaleBDataAddr =
        singleW == 1 ? reinterpret_cast<GM_ADDR>(
                           GmmSwigluOaiMxQuantUtils::GetTensorAddr<AscendC::fp8_e8m0_t>(0, weightScale)) :
                       weightScale;

    GM_ADDR groupListDataAddr = groupList;

    BlockMmadAddressParams blockMmadAddressParams{aDataAddr, bDataAddr,      nullptr,
                                                  nullptr,   scaleADataAddr, scaleBDataAddr};
    typename BlockEpilogue::Params epilogueParams{yDataAddr, yScaleDataAddr, gmmParams.baseM, gmmParams.baseN};
    if constexpr (EnableSwigluAttrs) {
        const auto& swigluParams_ = tilingData.swigluParams;
        epilogueParams.swigluMode = swigluParams_.swigluMode;
        epilogueParams.clampLimit = swigluParams_.clampLimit;
        epilogueParams.gluAlpha = swigluParams_.gluAlpha;
        epilogueParams.gluBias = swigluParams_.gluBias;
        epilogueParams.scaleAlg = swigluParams_.scaleAlg;
        epilogueParams.dstTypeMax = swigluParams_.dstTypeMax;
    }
    Params params = {{gmmParams.m, gmmParams.n, gmmParams.k, static_cast<int64_t>(1)},
                     blockMmadAddressParams,
                     epilogueParams,
                     groupListDataAddr,
                     gmmParams};

    {
        SwigluKernel op;
        op(params);
    }
    if constexpr (!BlockEpilogue::DIRECT_BF16_OUTPUT) {
        GmmSwigluOaiMxQuantTensorApi::ZeroPaddingScale(
            groupListDataAddr, yScaleDataAddr, gmmParams.m, gmmParams.n, gmmParams.groupNum, gmmParams.groupListType);
    }
}

#endif // VLLM_ASCEND_GMM_SWIGLU_OAI_MX_QUANT_TENSOR_API_KERNEL_H
