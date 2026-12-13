/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_bias_tiling.cpp
 * \brief
 */
#include <cmath>
#include <cstdint>
#include <limits>
#include "add_rms_norm_bias_tiling.h"
#include "log/ops_log.h"

namespace optiling {
constexpr uint32_t DTYPE_KEY_FP16 = 1;
constexpr uint32_t DTYPE_KEY_FP32 = 2;
constexpr uint32_t DTYPE_KEY_BF16 = 3;
constexpr uint32_t UB_USED = 1024;
constexpr uint32_t UB_FACTOR_B16 = 12288;
constexpr uint32_t UB_FACTOR_B32 = 10240;
constexpr uint32_t UB_FACTOR_B16_CUTD = 12096;
constexpr uint32_t UB_FACTOR_B32_CUTD = 9696;

constexpr uint32_t UB_FACTOR_B32_WITH_BETA = 9216;
constexpr uint32_t UB_FACTOR_B16_WITH_BETA = 11264;
// 24 * 8032 + 2560 = 195,328 B <= 195,584 B (192 KiB - UB_USED);
// 32-element aligned like the other CUTD caps (exact 8-element max is 8040 -> 195,520 B).
constexpr uint32_t UB_FACTOR_B32_CUTD_WITH_BETA = 8032;
constexpr uint32_t UB_FACTOR_B16_CUTD_WITH_BETA = 10752;
constexpr uint64_t SINGLE_N_MAX_BUFFER = 195584;
constexpr uint64_t UINT32_LIMIT = std::numeric_limits<uint32_t>::max();
constexpr uint32_t SMALL_REDUCE_NUM_WITH_BETA = 1600;
constexpr uint32_t FP32_WEIGHT_WITH_BETA = 28;
constexpr uint32_t OTHER_WEIGHT_WITH_BETA = 20;
constexpr size_t NUM_WITH_BETA = 4;

constexpr uint32_t BLOCK_ALIGN_NUM = 16;
constexpr uint32_t FLOAT_BLOCK_ALIGN_NUM = 8;
constexpr uint32_t SMALL_REDUCE_NUM = 2000;
constexpr uint32_t MODE_NORMAL = 0;
constexpr uint32_t MODE_SPLIT_D = 1;
constexpr uint32_t MODE_MERGE_N = 2;
constexpr uint32_t MODE_SINGLE_N = 3;
constexpr uint32_t MODE_MULTI_N = 4;
constexpr int32_t INPUT_X1_INDEX = 0;
constexpr int32_t INPUT_X2_INDEX = 1;
constexpr int32_t INPUT_GAMMA_INDEX = 2;
constexpr int32_t INPUT_BETA_INDEX = 3;
constexpr int32_t OUTPUT_Y_INDEX = 0;
constexpr int32_t OUTPUT_RSTD_INDEX = 1;
constexpr int32_t OUTPUT_X_INDEX = 2;
constexpr size_t MAX_DIM_NUM = 8;
constexpr size_t MIN_DIM_X = 1;
constexpr size_t MIN_DIM_GAMMA = 1;
constexpr size_t FP32_WEIGHT = 24;
constexpr size_t OTHER_WEIGHT = 18;
constexpr size_t DIV_FACTOR = 260;
constexpr size_t FLOAT_PER_REPEAT = 64;
constexpr size_t USE_SIZE = 256;
constexpr size_t NUM = 2;
constexpr int32_t TEN = 10;

constexpr int32_t PERFORMANC_DIM_ZERO = 0;
constexpr int32_t PERFORMANC_DIM_ONE = 1;
constexpr int32_t PERFORMANC_DIM_TWO = 2;
constexpr int32_t PERFORMANC_DIM_THREE = 3;
constexpr int32_t PERFORMANC_DIM_ONE_MAX = 512;
constexpr int32_t PERFORMANC_DIM_TWO_MAX = 8;
constexpr int32_t PERFORMANC_DIM_THREE_MAX = 5120;

static uint8_t getPerformanceFlag(
    platform_ascendc::SocVersion socVersion, uint32_t num_col, gert::Shape x_shape, gert::Shape gamma_shape,
    uint32_t xDtypeKey)
{
    uint8_t isPerformance = 0;
    if (socVersion != platform_ascendc::SocVersion::ASCEND910B) {
        return isPerformance;
    }
    size_t xDimNum = x_shape.GetDimNum();
    size_t gammaDimNum = gamma_shape.GetDimNum();
    bool dimOK = ((xDimNum == PERFORMANC_DIM_TWO || xDimNum == PERFORMANC_DIM_THREE) && gammaDimNum == PERFORMANC_DIM_ONE);
    bool sizeOk = num_col <= PERFORMANC_DIM_THREE_MAX && 
        ((xDimNum == PERFORMANC_DIM_TWO && x_shape.GetDim(PERFORMANC_DIM_ZERO) <= PERFORMANC_DIM_ONE_MAX) || 
         (xDimNum == PERFORMANC_DIM_THREE && x_shape.GetDim(PERFORMANC_DIM_ZERO) <= PERFORMANC_DIM_ONE_MAX && x_shape.GetDim(PERFORMANC_DIM_ONE) <= PERFORMANC_DIM_TWO_MAX));
    bool dtypeOk = (xDtypeKey == DTYPE_KEY_FP16 || xDtypeKey == DTYPE_KEY_BF16);
    if(dimOK && sizeOk && dtypeOk) {
        isPerformance = 1;
    }
    return isPerformance;
}

static ge::graphStatus SetByDtype(ge::DataType dataType, uint32_t& dtypeKey, uint32_t& dataPerBlock)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            dtypeKey = DTYPE_KEY_FP16;
            dataPerBlock = BLOCK_ALIGN_NUM;
            return ge::GRAPH_SUCCESS;
        case ge::DT_BF16:
            dtypeKey = DTYPE_KEY_BF16;
            dataPerBlock = BLOCK_ALIGN_NUM;
            return ge::GRAPH_SUCCESS;
        case ge::DT_FLOAT:
            dtypeKey = DTYPE_KEY_FP32;
            dataPerBlock = FLOAT_BLOCK_ALIGN_NUM;
            return ge::GRAPH_SUCCESS;
        default:
            return ge::GRAPH_FAILED;
    }
}

static ge::graphStatus CheckInputOutputDim(const gert::TilingContext* context)
{
    const gert::StorageShape* x1_shape = context->GetInputShape(INPUT_X1_INDEX);
    const gert::StorageShape* x2_shape = context->GetInputShape(INPUT_X2_INDEX);
    const gert::StorageShape* gamma_shape = context->GetInputShape(INPUT_GAMMA_INDEX);
    const gert::StorageShape* y_shape = context->GetOutputShape(OUTPUT_Y_INDEX);
    const gert::StorageShape* rstd_shape = context->GetOutputShape(OUTPUT_RSTD_INDEX);
    const gert::StorageShape* x_shape = context->GetOutputShape(OUTPUT_X_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(context, x1_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstd_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    size_t x1DimNum = x1_shape->GetStorageShape().GetDimNum();
    size_t x2DimNum = x2_shape->GetStorageShape().GetDimNum();
    size_t gammaDimNum = gamma_shape->GetStorageShape().GetDimNum();
    size_t yDimNum = y_shape->GetStorageShape().GetDimNum();
    size_t rstdDimNum = rstd_shape->GetStorageShape().GetDimNum();
    size_t xDimNum = x_shape->GetStorageShape().GetDimNum();

    OP_CHECK_IF(
        x1DimNum > MAX_DIM_NUM || x1DimNum < MIN_DIM_X,
        OP_LOGE(context, "Input x1's dim num should not greater than 8 or smaller than 1."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        gammaDimNum > MAX_DIM_NUM || gammaDimNum < MIN_DIM_GAMMA,
        OP_LOGE(context, "Input gamma's dim num should not greater than 8 or smaller than 1."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        x1DimNum != yDimNum, OP_LOGE(context, "Input x's dim num must equal to output y's dim num."),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        x1DimNum != x2DimNum,
        OP_LOGE(context, "Input x2/x1 shape invalid, dim num is not equal x1 dim."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (yDimNum != xDimNum) || (xDimNum != x1DimNum) || (rstdDimNum != x1DimNum),
        OP_LOGE(context, "Output y/x/rstd shape invalid, dim num is not equal x1 dim."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        x1DimNum < gammaDimNum, OP_LOGE(context, "X1 dim num should not be smaller than gamma dim num."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckInputOutputShape(const gert::TilingContext* context)
{
    OP_CHECK_IF(CheckInputOutputDim(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Input Dim invalid."),
        return ge::GRAPH_FAILED);
    const gert::StorageShape* x1_shape = context->GetInputShape(INPUT_X1_INDEX);
    const gert::StorageShape* x2_shape = context->GetInputShape(INPUT_X2_INDEX);
    const gert::StorageShape* gamma_shape = context->GetInputShape(INPUT_GAMMA_INDEX);
    const gert::StorageShape* y_shape = context->GetOutputShape(OUTPUT_Y_INDEX);
    const gert::StorageShape* rstd_shape = context->GetOutputShape(OUTPUT_RSTD_INDEX);
    const gert::StorageShape* x_shape = context->GetOutputShape(OUTPUT_X_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(context, x1_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstd_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    size_t x1DimNum = x1_shape->GetStorageShape().GetDimNum();
    size_t gammaDimNum = gamma_shape->GetStorageShape().GetDimNum();

    for (uint32_t i = 0; i < x1DimNum; i++) {
        OP_CHECK_IF(
            x1_shape->GetStorageShape().GetDim(i) <= 0,
            OP_LOGE(context, "Input x1 shape dims must be greater than 0."),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            x2_shape->GetStorageShape().GetDim(i) != x1_shape->GetStorageShape().GetDim(i),
            OP_LOGE(context, "Input x2/x1 shape invalid, shape is not equal x1 shape."), return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            (y_shape->GetStorageShape().GetDim(i) != x1_shape->GetStorageShape().GetDim(i)) ||
                (x_shape->GetStorageShape().GetDim(i) != x1_shape->GetStorageShape().GetDim(i)),
            OP_LOGE(context, "Input y/x shape invalid, shape is not equal x1 shape."), return ge::GRAPH_FAILED);
    }
    for (uint32_t i = 0; i < x1DimNum - gammaDimNum; i++) {
        OP_CHECK_IF(
            rstd_shape->GetStorageShape().GetDim(i) != x2_shape->GetStorageShape().GetDim(i),
            OP_LOGE(context, "Output rstd shape invalid, shape is not equal x1 first few dim."),
            return ge::GRAPH_FAILED);
    }
    for (uint32_t i = 0; i < gammaDimNum; i++) {
        OP_CHECK_IF(
            gamma_shape->GetStorageShape().GetDim(i) != x1_shape->GetStorageShape().GetDim(x1DimNum - gammaDimNum + i),
            OP_LOGE(context, "Input gamma shape invalid, gamma shape is not equal x1 last few dim."),
            return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            rstd_shape->GetStorageShape().GetDim(x1DimNum - 1 - i) != 1,
            OP_LOGE(context, "Output rstd shape invalid, last few dim is not equal to 1."),
            return ge::GRAPH_FAILED);
    }
    if (context->GetOptionalInputDesc(INPUT_BETA_INDEX) != nullptr) {
        const gert::StorageShape* beta_shape = context->GetOptionalInputShape(INPUT_BETA_INDEX);
        OP_CHECK_NULL_WITH_CONTEXT(context, beta_shape);
        const auto& betaStorage = beta_shape->GetStorageShape();
        OP_CHECK_IF(
            betaStorage.GetDimNum() != gammaDimNum,
            OP_LOGE(context, "Input beta shape invalid, dim num must match gamma dim num."),
            return ge::GRAPH_FAILED);
        for (size_t i = 0; i < gammaDimNum; i++) {
            OP_CHECK_IF(
                betaStorage.GetDim(i) != gamma_shape->GetStorageShape().GetDim(i),
                OP_LOGE(context, "Input beta shape invalid, shape must match gamma shape."),
                return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetCompileParameters(
    gert::TilingContext* context, uint32_t& numCore, uint64_t& ubSize)
{
    numCore = 0U;
    ubSize = 0U;
    auto ptrCompileInfo = reinterpret_cast<const AddRmsNormBiasCompileInfo*>(context->GetCompileInfo());
    if (ptrCompileInfo == nullptr) {
        OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
        auto ascendc_platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        numCore = ascendc_platform.GetCoreNumAiv();
        ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    } else {
        numCore = ptrCompileInfo->totalCoreNum;
        ubSize = ptrCompileInfo->totalUbSize;
    }
    OP_CHECK_IF(numCore == 0U, OP_LOGE(context, "AIV core num must be greater than 0."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ubSize <= UB_USED || ubSize > UINT32_LIMIT,
        OP_LOGE(context, "UB size must be greater than reserved size and within UINT32_MAX."),
        return ge::GRAPH_FAILED);
    ubSize -= UB_USED;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CalculateRowAndColParameters(
    gert::TilingContext* context, uint32_t& numRow, uint32_t& numCol)
{
    const gert::Shape& x1_shape = context->GetInputShape(INPUT_X1_INDEX)->GetStorageShape();
    const gert::Shape& gamma_shape = context->GetInputShape(INPUT_GAMMA_INDEX)->GetStorageShape();
    const size_t x1DimNum = x1_shape.GetDimNum();
    const size_t gammaDimNum = gamma_shape.GetDimNum();

    uint64_t colCount = 1U;
    for (size_t i = 0; i < gammaDimNum; ++i) {
        const uint64_t dim = static_cast<uint64_t>(gamma_shape.GetDim(i));
        OP_CHECK_IF(
            dim > UINT32_LIMIT / colCount,
            OP_LOGE(context, "AddRmsNormBias normalized size exceeds UINT32_MAX."),
            return ge::GRAPH_FAILED);
        colCount *= dim;
    }

    uint64_t rowCount = 1U;
    for (size_t i = 0; i < x1DimNum - gammaDimNum; ++i) {
        const uint64_t dim = static_cast<uint64_t>(x1_shape.GetDim(i));
        OP_CHECK_IF(
            dim > UINT32_LIMIT / rowCount,
            OP_LOGE(context, "AddRmsNormBias row count exceeds UINT32_MAX."),
            return ge::GRAPH_FAILED);
        rowCount *= dim;
    }
    OP_CHECK_IF(
        rowCount > UINT32_LIMIT / colCount,
        OP_LOGE(context, "AddRmsNormBias total element count exceeds legacy 32-bit GM offset limit."),
        return ge::GRAPH_FAILED);
    numCol = static_cast<uint32_t>(colCount);
    numRow = static_cast<uint32_t>(rowCount);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetEpsilonParameter(gert::TilingContext* context, float& epsilon)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const float* epsPtr = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, epsPtr);
    epsilon = *epsPtr;
    OP_CHECK_IF(
        !std::isfinite(epsilon) || epsilon < 0,
        OP_LOGE(context, "Epsilon must be finite and nonnegative, please check."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static void CalculateBlockParameters(
    uint32_t numRow, uint32_t numCore, uint32_t& blockFactor, uint32_t& latsBlockFactor, uint32_t& useCoreNum)
{
    blockFactor = static_cast<uint32_t>(CeilDiv<uint64_t>(numRow, numCore));
    useCoreNum = static_cast<uint32_t>(CeilDiv<uint64_t>(numRow, blockFactor));
    latsBlockFactor = numRow - blockFactor * (useCoreNum - 1);
}

static ge::graphStatus SetDataTypeParameters(
    gert::TilingContext* context, ge::DataType& data_type, uint32_t& dtype_key, uint32_t& data_per_block)
{
    const gert::CompileTimeTensorDesc* x1Desc = context->GetInputDesc(INPUT_X1_INDEX);
    const gert::CompileTimeTensorDesc* rstdDesc = context->GetOutputDesc(OUTPUT_RSTD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context, rstdDesc);

    data_type = x1Desc->GetDataType();
    OP_CHECK_IF(
        SetByDtype(data_type, dtype_key, data_per_block) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "AddRmsNormBias only supports FP16, BF16, and FP32 input dtypes."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        rstdDesc->GetDataType() != ge::DT_FLOAT,
        OP_LOGE(context, "AddRmsNormBias requires FP32 rstd output."),
        return ge::GRAPH_FAILED);

    const gert::CompileTimeTensorDesc* matchingDescs[] = {
        context->GetInputDesc(INPUT_X2_INDEX),
        context->GetInputDesc(INPUT_GAMMA_INDEX),
        context->GetOutputDesc(OUTPUT_Y_INDEX),
        context->GetOutputDesc(OUTPUT_X_INDEX),
    };
    for (const auto* desc : matchingDescs) {
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        OP_CHECK_IF(
            desc->GetDataType() != data_type,
            OP_LOGE(context, "AddRmsNormBias requires matching x1/x2/gamma/y/x dtypes."),
            return ge::GRAPH_FAILED);
    }

    const auto betaDesc = context->GetOptionalInputDesc(INPUT_BETA_INDEX);
    if (betaDesc != nullptr) {
        OP_CHECK_IF(
            betaDesc->GetDataType() != data_type,
            OP_LOGE(context, "AddRmsNormBias beta dtype must match x1/gamma dtype."),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateModeUbCapacity(
    const gert::TilingContext* context, uint32_t modeKey, uint32_t numCol, uint32_t ubFactor, uint32_t rowFactor,
    uint32_t dtypeKey, bool hasBeta, uint64_t ubSize)
{
    uint64_t requiredBytes = 0U;
    uint64_t budgetBytes = ubSize;
    if (modeKey == MODE_NORMAL) {
        const uint64_t elemBytes = (dtypeKey == DTYPE_KEY_FP32) ? (hasBeta ? 20U : 16U) : (hasBeta ? 16U : 14U);
        requiredBytes = static_cast<uint64_t>(ubFactor) * elemBytes +
                        (static_cast<uint64_t>(rowFactor) + FLOAT_PER_REPEAT) * sizeof(float);
    } else if (modeKey == MODE_SPLIT_D) {
        // Legacy SplitD kernel computes CEIL_DIV(num_col, ub_factor) as (x + y - 1) / y in uint32_t.
        OP_CHECK_IF(
            static_cast<uint64_t>(numCol) + static_cast<uint64_t>(ubFactor) - 1U > UINT32_LIMIT,
            OP_LOGE(context, "AddRmsNormBias SplitD column tiling exceeds 32-bit CEIL_DIV range."),
            return ge::GRAPH_FAILED);
        const uint64_t elemBytes = (dtypeKey == DTYPE_KEY_FP32) ? (hasBeta ? 24U : 20U) : (hasBeta ? 18U : 16U);
        // SplitD fixed buffers: outQueueRstd (rowFactor * 4) + sumBuf (rowFactor * 8 * 4) + reduceFp32Buf (64 * 4).
        requiredBytes = static_cast<uint64_t>(ubFactor) * elemBytes +
                        (static_cast<uint64_t>(rowFactor) * (1U + FLOAT_BLOCK_ALIGN_NUM) + FLOAT_PER_REPEAT) *
                            sizeof(float);
        // Existing CUTD caps (12096/10752/9696) allocate up to 196,480 B <= 192 KiB physical UB.
        budgetBytes = ubSize + UB_USED;
    } else if (modeKey == MODE_SINGLE_N) {
        // KernelAddRmsNormBiasSingleN allocates a fixed MAXBUFFER (195,584 B) unitBuf.
        requiredBytes = SINGLE_N_MAX_BUFFER;
    } else {
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        requiredBytes > budgetBytes,
        OP_LOGE(context, "AddRmsNormBias UB budget %llu is insufficient for mode %u (requires %llu bytes).",
                static_cast<unsigned long long>(budgetBytes), modeKey,
                static_cast<unsigned long long>(requiredBytes)),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static void ConfigureMergeNMode(
    AddRMSNormBiasTilingData* tiling, bool noBeta, uint32_t dtypKey, uint64_t ubSize,
    uint32_t numColAlign, uint32_t isPerformance, uint32_t& modeKey, uint32_t& rowFactor, uint32_t& ubFactor)
{
    const uint64_t numColAlignWeight =
        noBeta ? ((dtypKey == DTYPE_KEY_FP32) ? FP32_WEIGHT : OTHER_WEIGHT)
               : ((dtypKey == DTYPE_KEY_FP32) ? FP32_WEIGHT_WITH_BETA : OTHER_WEIGHT_WITH_BETA);
    const uint64_t rowBytes =
        static_cast<uint64_t>(numColAlign) * numColAlignWeight + static_cast<uint64_t>(DIV_FACTOR);
    rowFactor = static_cast<uint32_t>(ubSize / rowBytes);
    if (rowFactor == 0U) {
        modeKey = MODE_NORMAL;
        rowFactor = FLOAT_PER_REPEAT;
        return;
    }
    modeKey = MODE_MERGE_N;
    ubFactor = rowFactor * numColAlign;

    const uint32_t mulLoopFp32 = numColAlign / 64;
    const uint32_t mulTailFp32 = numColAlign - mulLoopFp32 * 64;
    const uint8_t dstRepStrideFp32 = numColAlign / 8;

    const uint32_t mulLoopFp16 = numColAlign / 128;
    const uint32_t mulTailFp16 = numColAlign - mulLoopFp16 * 128;
    const uint8_t dstRepStrideFp16 = numColAlign / 16;

    tiling->set_is_performance(isPerformance);
    tiling->set_mul_loop_fp32(mulLoopFp32);
    tiling->set_mul_tail_fp32(mulTailFp32);
    tiling->set_dst_rep_stride_fp32(dstRepStrideFp32);
    tiling->set_mul_loop_fp16(mulLoopFp16);
    tiling->set_mul_tail_fp16(mulTailFp16);
    tiling->set_dst_rep_stride_fp16(dstRepStrideFp16);
}

static void ConfigureMultiNMode(
    bool noBeta, uint64_t ubSize, uint32_t numColAlign, uint32_t& modeKey, uint32_t& rowFactor, uint32_t& ubFactor)
{
    const uint64_t reservedBytes = static_cast<uint64_t>(USE_SIZE) +
        static_cast<uint64_t>(numColAlign) * static_cast<uint64_t>(noBeta ? NUM : NUM_WITH_BETA);
    if (ubSize > reservedBytes) {
        rowFactor = static_cast<uint32_t>(
            (ubSize - reservedBytes) / (static_cast<uint64_t>(numColAlign) * BLOCK_ALIGN_NUM + FLOAT_PER_REPEAT));
    } else {
        rowFactor = 0U;
    }
    if (rowFactor == 0U) {
        modeKey = MODE_NORMAL;
        rowFactor = FLOAT_PER_REPEAT;
    } else {
        modeKey = MODE_MULTI_N;
        ubFactor = rowFactor * numColAlign;
    }
}

static void DetermineModeParameters(
    AddRMSNormBiasTilingData* tiling, platform_ascendc::SocVersion socVersion,
    uint32_t numCol, uint32_t& ubFactor, uint32_t& rowFactor, uint32_t blockFactor,
    uint32_t latsBlockFactor, ge::DataType dataType, uint32_t dtypKey, uint64_t ubSize,
    uint32_t dataPerBlock, uint32_t numColAlign, uint32_t& modeKey, uint32_t isPerformance)
{
    const bool noBeta = (tiling->get_nullptr_beta() == 1);
    const uint32_t mergeLimit = noBeta ? SMALL_REDUCE_NUM : SMALL_REDUCE_NUM_WITH_BETA;
    if (numCol > ubFactor) {
        modeKey = MODE_SPLIT_D;
        if (dataType == ge::DT_FLOAT) {
            ubFactor = noBeta ? UB_FACTOR_B32_CUTD : UB_FACTOR_B32_CUTD_WITH_BETA;
        } else {
            ubFactor = noBeta ? UB_FACTOR_B16_CUTD : UB_FACTOR_B16_CUTD_WITH_BETA;
        }
        uint64_t colTileNum = CeilDiv<uint64_t>(numCol, ubFactor);
        ubFactor = static_cast<uint32_t>(CeilDiv<uint64_t>(numCol, colTileNum * dataPerBlock) * dataPerBlock);
    } else if (blockFactor == 1 && socVersion != platform_ascendc::SocVersion::ASCEND310P) {
        modeKey = MODE_SINGLE_N;
    } else if (socVersion != platform_ascendc::SocVersion::ASCEND310P && numColAlign <= mergeLimit) {
        ConfigureMergeNMode(tiling, noBeta, dtypKey, ubSize, numColAlign, isPerformance, modeKey, rowFactor, ubFactor);
    } else if ((dataType == ge::DT_FLOAT16 || isPerformance == 1) && numCol == numColAlign) {
        ConfigureMultiNMode(noBeta, ubSize, numColAlign, modeKey, rowFactor, ubFactor);
    }
    uint32_t rowLoop = static_cast<uint32_t>(CeilDiv<uint64_t>(blockFactor, rowFactor));
    uint32_t lastBlockRowLoop = static_cast<uint32_t>(CeilDiv<uint64_t>(latsBlockFactor, rowFactor));
    uint32_t rowTail = blockFactor - (rowLoop - 1) * rowFactor;
    uint32_t lastBlockRowTail = latsBlockFactor - (lastBlockRowLoop - 1) * rowFactor;
    tiling->set_row_loop(rowLoop);
    tiling->set_last_block_row_loop(lastBlockRowLoop);
    tiling->set_row_tail(rowTail);
    tiling->set_last_block_row_tail(lastBlockRowTail);
}

static void SetTilingParameters(
    AddRMSNormBiasTilingData* tiling, uint32_t num_row, uint32_t num_col, uint32_t numColAlign, 
    uint32_t block_factor, uint32_t latsBlockFactor, uint32_t row_factor,
    uint32_t ub_factor, float epsilon)
{
    const float avg_factor = (num_col == 0) ? 0 : 1.0f / num_col;
    tiling->set_num_row(num_row);
    tiling->set_num_col(num_col);
    tiling->set_num_col_align(numColAlign);
    tiling->set_block_factor(block_factor);
    tiling->set_last_block_factor(latsBlockFactor);
    tiling->set_row_factor(row_factor);
    tiling->set_ub_factor(ub_factor);
    tiling->set_epsilon(epsilon);
    tiling->set_avg_factor(avg_factor);
}

static ge::graphStatus SaveTilingData(
    gert::TilingContext* context, AddRMSNormBiasTilingData* tiling, uint32_t dtype_key, uint32_t mode_key)
{
    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData->GetData());
    OP_CHECK_IF(
        rawTilingData->GetCapacity() < tiling->GetDataSize(),
        OP_LOGE(context, "AddRmsNormBias tiling buffer is too small."), return ge::GRAPH_FAILED);
    const uint32_t tiling_key = dtype_key * 10 + mode_key;
    context->SetTilingKey(tiling_key);
    tiling->SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling->GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context)
{
    constexpr size_t sysWorkspaceSize = 16 * 1024 * 1024;
    constexpr size_t usrSize = 256;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static void LogTilingResults(
    gert::TilingContext* context, AddRMSNormBiasTilingData* tiling, uint32_t mode_key, uint32_t dtype_key,
    uint32_t use_core_num, float epsilon)
{
    OPS_LOG_I(context, "Tiling Key: %u", dtype_key * TEN + mode_key);
    OPS_LOG_I(context, "Block Dim: %u", use_core_num);
    OPS_LOG_I(context, "usr Workspace: 256");
    OPS_LOG_I(
        context,
        "num_row: %d, num_col: %d, block_factor: %d, row_factor: %d, ub_factor: %d, epsilon: %f, avg_factor: %f",
        tiling->get_num_row(), tiling->get_num_col(), tiling->get_block_factor(), tiling->get_row_factor(),
        tiling->get_ub_factor(), epsilon, tiling->get_avg_factor());
}

static ge::graphStatus Tiling4AddRmsNormBias(gert::TilingContext* context)
{
    OP_LOGI("Tiling4AddRmsNormBias", "Enter Tiling4AddRmsNormBias");
    OPS_LOG_D(context, "Tiling4AddRmsNormBias1 running. \n");
    OP_CHECK_IF(
        CheckInputOutputShape(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "Input shape invalid."),
        return ge::GRAPH_FAILED);

    // Dispatch before GetCompileParameters subtracts the legacy UB reserve.
    auto compileInfo = reinterpret_cast<const AddRmsNormBiasCompileInfo*>(context->GetCompileInfo());
    platform_ascendc::SocVersion socVersion;
    if (compileInfo != nullptr) {
        socVersion = compileInfo->socVersion;
    } else {
        OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        socVersion = platform.GetSocVersion();
    }
    if (socVersion == platform_ascendc::SocVersion::ASCEND950) {
        return addRmsNormBiasRegbase::TilingAddRmsNormBiasRegbase(context);
    }

    AddRMSNormBiasTilingData tiling;

    const bool hasBeta = (context->GetOptionalInputDesc(INPUT_BETA_INDEX) != nullptr);
    tiling.set_nullptr_beta(hasBeta ? 0 : 1);

    uint32_t num_core;
    uint64_t ub_size;
    if (GetCompileParameters(context, num_core, ub_size) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    uint32_t num_row;
    uint32_t num_col;
    if (CalculateRowAndColParameters(context, num_row, num_col) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    float epsilon = 0;
    if (GetEpsilonParameter(context, epsilon) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType data_type = ge::DT_FLOAT16;
    uint32_t dtype_key;
    uint32_t data_per_block;
    if (SetDataTypeParameters(context, data_type, dtype_key, data_per_block) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t numColAlign64 = CeilDiv<uint64_t>(num_col, data_per_block) * data_per_block;
    OP_CHECK_IF(
        numColAlign64 > UINT32_LIMIT,
        OP_LOGE(context, "AddRmsNormBias aligned column count exceeds UINT32_MAX."),
        return ge::GRAPH_FAILED);
    uint32_t numColAlign = static_cast<uint32_t>(numColAlign64);
    uint32_t block_factor;
    uint32_t latsBlockFactor;
    uint32_t use_core_num;
    CalculateBlockParameters(num_row, num_core, block_factor, latsBlockFactor, use_core_num);
    uint32_t mode_key = MODE_NORMAL;
    uint32_t row_factor = FLOAT_PER_REPEAT;
    uint32_t ub_factor = hasBeta ? ((dtype_key == DTYPE_KEY_FP32) ? UB_FACTOR_B32_WITH_BETA : UB_FACTOR_B16_WITH_BETA)
                                 : ((dtype_key == DTYPE_KEY_FP32) ? UB_FACTOR_B32 : UB_FACTOR_B16);
    const gert::Shape x1_shape = context->GetInputShape(INPUT_X1_INDEX)->GetStorageShape();
    const gert::Shape gamma_shape = context->GetInputShape(INPUT_GAMMA_INDEX)->GetStorageShape();
    uint8_t isPerformance = getPerformanceFlag(socVersion, num_col, x1_shape, gamma_shape, dtype_key);
    DetermineModeParameters(
        &tiling, socVersion,
        num_col, ub_factor, row_factor, block_factor, latsBlockFactor,
        data_type, dtype_key, ub_size, data_per_block,
        numColAlign, mode_key, isPerformance);
    if (ValidateModeUbCapacity(
            context, mode_key, num_col, ub_factor, row_factor, dtype_key, hasBeta, ub_size) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(use_core_num);
    SetTilingParameters(
        &tiling, num_row, num_col, numColAlign, block_factor, latsBlockFactor, row_factor, ub_factor, epsilon);
    if (SaveTilingData(context, &tiling, dtype_key, mode_key) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (SetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    LogTilingResults(context, &tiling, mode_key, dtype_key, use_core_num, epsilon);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4AddRmsNormBias(gert::TilingParseContext* context)
{
    OPS_LOG_D(context, "TilingPrepare4AddRmsNormBias running. \n");
    OP_LOGI(context, "TilingPrepare4AddRmsNormBias running.");
    auto compileInfo = context->GetCompiledInfo<AddRmsNormBiasCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->socVersion = ascendcPlatform.GetSocVersion();
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->totalUbSize);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddRmsNormBias).Tiling(Tiling4AddRmsNormBias).TilingParse<AddRmsNormBiasCompileInfo>(TilingPrepare4AddRmsNormBias);

} // namespace optiling
