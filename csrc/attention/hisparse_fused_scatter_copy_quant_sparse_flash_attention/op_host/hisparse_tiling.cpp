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
 * \file hisparse_tiling.cpp
 * \brief
 */

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include "hisparse_tiling.h"
#include "../op_kernel/hisparse_contract.h"
#include "../op_kernel/hisparse_template_tiling_key.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr uint32_t INPUT_COUNT = 15;
constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t HBM_KV_INDEX = 1;
constexpr uint32_t DRAM_KV_INDEX = 2;
constexpr uint32_t SOURCE_TABLE_INDEX = 3;
constexpr uint32_t RESIDENT_TABLE_INDEX = 4;
constexpr uint32_t HOT_TABLE_INDEX = 5;
constexpr uint32_t QUERY_ENDS_INDEX = 6;
constexpr uint32_t KEY_LENGTHS_INDEX = 7;
constexpr uint32_t FIRST_FILL_INDEX = 8;
constexpr uint32_t TOPK_SRC_IDS_INDEX = 9;
constexpr uint32_t TOPK_DST_SLOTS_INDEX = 10;
constexpr uint32_t TOPK_MISS_COUNTS_INDEX = 11;
constexpr uint32_t COPY_SRC_IDS_INDEX = 12;
constexpr uint32_t COPY_DST_SLOTS_INDEX = 13;
constexpr uint32_t COPY_COUNTS_INDEX = 14;

constexpr uint32_t SCALE_ATTR = 0;
constexpr uint32_t HBM_STRIDE_ATTR = 1;
constexpr uint32_t DRAM_STRIDE_ATTR = 2;
constexpr uint32_t SOURCE_STRIDE_ATTR = 3;
constexpr uint32_t RESIDENT_STRIDE_ATTR = 4;
constexpr uint32_t HOT_STRIDE_ATTR = 5;
constexpr uint32_t RESIDENT_NULL_ATTR = 6;

bool IsSupportedHeadCount(int64_t headCount)
{
    return headCount >= hisparse_detail::MIN_QUERY_HEAD_COUNT &&
        headCount <= hisparse_detail::MAX_QUERY_HEAD_COUNT &&
        hisparse_detail::IsSupportedHeadCount(static_cast<uint32_t>(headCount));
}

bool IsVector(const gert::Shape &shape, int64_t rows)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == rows;
}

bool IsMatrix(const gert::Shape &shape, int64_t rows, int64_t width)
{
    return shape.GetDimNum() == 3 && shape.GetDim(0) == rows && shape.GetDim(1) == 1 && shape.GetDim(2) == width;
}

ge::graphStatus CheckParameters(gert::TilingContext *context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr || context->GetAttrs() == nullptr ||
        context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t index = 0; index < INPUT_COUNT; ++index) {
        if (context->GetInputShape(index) == nullptr || context->GetInputDesc(index) == nullptr) {
            return ge::GRAPH_FAILED;
        }
    }

    const ge::DataType queryType = context->GetInputDesc(QUERY_INDEX)->GetDataType();
    if ((queryType != ge::DT_BF16 && queryType != ge::DT_FLOAT16) ||
        context->GetInputDesc(HBM_KV_INDEX)->GetDataType() != ge::DT_INT8 ||
        context->GetInputDesc(DRAM_KV_INDEX)->GetDataType() != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }
    for (uint32_t index = SOURCE_TABLE_INDEX; index < INPUT_COUNT; ++index) {
        if (context->GetInputDesc(index)->GetDataType() != ge::DT_INT32) {
            return ge::GRAPH_FAILED;
        }
    }

    const auto &query = context->GetInputShape(QUERY_INDEX)->GetOriginShape();
    const auto &queryEnds = context->GetInputShape(QUERY_ENDS_INDEX)->GetOriginShape();
    if (query.GetDimNum() != 3 || queryEnds.GetDimNum() != 1 || queryEnds.GetDim(0) <= 0) {
        return ge::GRAPH_FAILED;
    }
    const int64_t batchSize = queryEnds.GetDim(0);
    const int64_t queryCount = query.GetDim(0);
    if (queryCount <= 0 || query.GetDim(2) != hisparse_detail::QUERY_DIM ||
        !IsSupportedHeadCount(query.GetDim(1)) ||
        batchSize > INT32_MAX / hisparse_detail::MAX_QUERY_COUNT ||
        queryCount > static_cast<int64_t>(hisparse_detail::MAX_QUERY_COUNT) * batchSize) {
        return ge::GRAPH_FAILED;
    }

    for (uint32_t index : {HBM_KV_INDEX, DRAM_KV_INDEX}) {
        const auto &shape = context->GetInputShape(index)->GetOriginShape();
        if (shape.GetDimNum() != 4 || shape.GetDim(0) <= 0 || shape.GetDim(0) > UINT32_MAX ||
            !hisparse_detail::IsSupportedKvBlockSize(shape.GetDim(1)) ||
            shape.GetDim(2) != hisparse_detail::KV_HEAD_COUNT ||
            shape.GetDim(3) != hisparse_detail::PACKED_KV_ROW_BYTES) {
            return ge::GRAPH_FAILED;
        }
    }
    const int64_t blockSize = context->GetInputShape(HBM_KV_INDEX)->GetOriginShape().GetDim(1);
    if (blockSize != context->GetInputShape(DRAM_KV_INDEX)->GetOriginShape().GetDim(1)) {
        return ge::GRAPH_FAILED;
    }
    const auto *attrs = context->GetAttrs();
    for (uint32_t index = SOURCE_TABLE_INDEX; index <= HOT_TABLE_INDEX; ++index) {
        const auto &shape = context->GetInputShape(index)->GetOriginShape();
        const auto *stride = attrs->GetInt(SOURCE_STRIDE_ATTR + index - SOURCE_TABLE_INDEX);
        if (shape.GetDimNum() != 2 || shape.GetDim(0) != batchSize || shape.GetDim(1) <= 0 ||
            shape.GetDim(1) > INT32_MAX || stride == nullptr || *stride < shape.GetDim(1)) {
            return ge::GRAPH_FAILED;
        }
    }
    for (uint32_t index : {HBM_KV_INDEX, DRAM_KV_INDEX}) {
        const auto *stride = attrs->GetInt(HBM_STRIDE_ATTR + index - HBM_KV_INDEX);
        const int64_t blocks = context->GetInputShape(index)->GetOriginShape().GetDim(0);
        if (stride == nullptr || *stride < hisparse_detail::DensePageBytes(blockSize) ||
            *stride > INT64_MAX / blocks) {
            return ge::GRAPH_FAILED;
        }
    }
    if (!IsMatrix(context->GetInputShape(TOPK_DST_SLOTS_INDEX)->GetOriginShape(), queryCount,
            hisparse_detail::TOPK_CAPACITY) ||
        !IsMatrix(context->GetInputShape(TOPK_SRC_IDS_INDEX)->GetOriginShape(), queryCount,
            hisparse_detail::TOPK_CAPACITY) ||
        !IsVector(context->GetInputShape(TOPK_MISS_COUNTS_INDEX)->GetOriginShape(), queryCount) ||
        !IsVector(context->GetInputShape(FIRST_FILL_INDEX)->GetOriginShape(), batchSize) ||
        !IsVector(context->GetInputShape(KEY_LENGTHS_INDEX)->GetOriginShape(), batchSize) ||
        !IsMatrix(context->GetInputShape(COPY_SRC_IDS_INDEX)->GetOriginShape(), batchSize,
            hisparse_detail::COPY_CAPACITY) ||
        !IsMatrix(context->GetInputShape(COPY_DST_SLOTS_INDEX)->GetOriginShape(), batchSize,
            hisparse_detail::COPY_CAPACITY) ||
        !IsVector(context->GetInputShape(COPY_COUNTS_INDEX)->GetOriginShape(), batchSize)) {
        return ge::GRAPH_FAILED;
    }

    const auto *nullValue = attrs->GetInt(RESIDENT_NULL_ATTR);
    if (nullValue == nullptr || *nullValue < INT32_MIN || *nullValue > INT32_MAX) return ge::GRAPH_FAILED;
    const float *scaleValue = context->GetAttrs()->GetAttrPointer<float>(SCALE_ATTR);
    return scaleValue != nullptr && std::isfinite(*scaleValue) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

ge::graphStatus TilingHisparseFusedScatterCopyQuantSparseFlashAttention(gert::TilingContext *context)
{
    if (CheckParameters(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const auto &query = context->GetInputShape(QUERY_INDEX)->GetOriginShape();
    const auto &hbmKv = context->GetInputShape(HBM_KV_INDEX)->GetOriginShape();
    const auto &dramKv = context->GetInputShape(DRAM_KV_INDEX)->GetOriginShape();
    const auto &sourceTable = context->GetInputShape(SOURCE_TABLE_INDEX)->GetOriginShape();
    const auto &residentTable = context->GetInputShape(RESIDENT_TABLE_INDEX)->GetOriginShape();
    const auto &hotTable = context->GetInputShape(HOT_TABLE_INDEX)->GetOriginShape();
    const auto *attrs = context->GetAttrs();
    const auto &queryEnds = context->GetInputShape(QUERY_ENDS_INDEX)->GetOriginShape();
    const float scaleValue = *context->GetAttrs()->GetAttrPointer<float>(SCALE_ATTR);

    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    const uint32_t aicCoreNum = platform.GetCoreNumAic();
    const uint32_t aivCoreNum = platform.GetCoreNumAiv();
    // CANN may report the 910B binary-sharing family for an Ascend910C target.
    const auto soc = platform.GetSocVersion();
    const bool arch22 = soc == platform_ascendc::SocVersion::ASCEND910B ||
        soc == platform_ascendc::SocVersion::ASCEND910_93;
    if (!arch22 && soc != platform_ascendc::SocVersion::ASCEND950) return ge::GRAPH_FAILED;
    const uint32_t queryCount = static_cast<uint32_t>(query.GetDim(0));
    const uint32_t heads = static_cast<uint32_t>(query.GetDim(1));
    const uint32_t usedCores = arch22 ? std::min(queryCount, aicCoreNum) : aicCoreNum;
    if (usedCores == 0 || aivCoreNum < 2 * usedCores || (!arch22 && (aicCoreNum & 1U) != 0)) {
        return ge::GRAPH_FAILED;
    }

    HisparseFusedScatterCopyQuantSparseFlashAttentionTilingData tilingData;
    tilingData.baseParams.set_batchSize(static_cast<uint32_t>(queryEnds.GetDim(0)));
    tilingData.baseParams.set_seqSize(hisparse_detail::TOPK_CAPACITY);
    tilingData.baseParams.set_qSeqSize(static_cast<uint32_t>(query.GetDim(0)));
    tilingData.baseParams.set_nNumOfQInOneGroup(static_cast<uint32_t>(query.GetDim(1)));
    tilingData.baseParams.set_sparseBlockCount(hisparse_detail::TOPK_CAPACITY);
    tilingData.baseParams.set_sparseMode(0);
    tilingData.baseParams.set_outputLayout(1);
    const uint32_t blockSize = static_cast<uint32_t>(hbmKv.GetDim(1));
    tilingData.baseParams.set_blockSize(blockSize);
    uint32_t blockShift = 0;
    for (uint32_t n = blockSize; n > 1; n >>= 1) {
        ++blockShift;
    }
    tilingData.set_blockShift(blockShift);
    tilingData.baseParams.set_maxBlockNumPerBatch(static_cast<uint32_t>(hotTable.GetDim(1)));
    tilingData.baseParams.set_isActualLenDimsNull(0);
    tilingData.baseParams.set_isActualLenDimsKVNull(0);
    tilingData.baseParams.set_dSizeVInput(hisparse_detail::PACKED_KV_ROW_BYTES);
    tilingData.baseParams.set_scaleValue(scaleValue);
    tilingData.singleCoreParams.set_usedCoreNum(usedCores);
    tilingData.set_sourceWidth(static_cast<uint32_t>(sourceTable.GetDim(1)));
    tilingData.set_residentWidth(static_cast<uint32_t>(residentTable.GetDim(1)));
    tilingData.set_hotWidth(static_cast<uint32_t>(hotTable.GetDim(1)));
    tilingData.set_hbmPageStride(*attrs->GetInt(HBM_STRIDE_ATTR));
    tilingData.set_dramPageStride(*attrs->GetInt(DRAM_STRIDE_ATTR));
    tilingData.set_sourceTableStride(*attrs->GetInt(SOURCE_STRIDE_ATTR));
    tilingData.set_residentTableStride(*attrs->GetInt(RESIDENT_STRIDE_ATTR));
    tilingData.set_hotTableStride(*attrs->GetInt(HOT_STRIDE_ATTR));
    tilingData.set_residentNullValue(*attrs->GetInt(RESIDENT_NULL_ATTR));
    tilingData.set_hbmPhysicalBlocks(static_cast<uint32_t>(hbmKv.GetDim(0)));
    tilingData.set_dramPhysicalBlocks(static_cast<uint32_t>(dramKv.GetDim(0)));

    auto *rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = platform.GetLibApiWorkSpaceSize() + (arch22 ?
        hisparse_detail::Arch22WorkspaceBytes(usedCores, heads) :
        hisparse_detail::UserWorkspaceBytes(usedCores, queryCount));
    context->SetBlockDim(arch22 ? platform.CalcTschBlockDim(2 * usedCores, usedCores, 2 * usedCores) : usedCores);
    context->SetTilingKey(GET_TPL_TILING_KEY(
        !arch22 && heads == hisparse_detail::MAX_QUERY_HEAD_COUNT));
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

struct HisparseFusedScatterCopyQuantSparseFlashAttentionCompileInfo {};

ge::graphStatus TilingPrepareHisparseFusedScatterCopyQuantSparseFlashAttention(gert::TilingParseContext *)
{
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_OPTILING(HisparseFusedScatterCopyQuantSparseFlashAttention)
    .Tiling(TilingHisparseFusedScatterCopyQuantSparseFlashAttention)
    .TilingParse<HisparseFusedScatterCopyQuantSparseFlashAttentionCompileInfo>(
        TilingPrepareHisparseFusedScatterCopyQuantSparseFlashAttention);
} // namespace optiling
