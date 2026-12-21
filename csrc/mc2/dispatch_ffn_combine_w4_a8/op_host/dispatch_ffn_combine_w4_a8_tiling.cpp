/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file dispatch_ffn_combine_tiling_w4_a8_tiling.cpp
 * \brief
 */
#include "vector"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "tiling_base/error_log.h"
#include "register/op_def_registry.h"
#include "dispatch_ffn_combine_w4_a8_tiling.h"
#include <vector>
#include <map>
#include <algorithm>
#include "moe_init_routing_quant_v2/moe_init_routing_quant_v2_tiling.h"

using namespace AscendC;
using namespace ge;

namespace {
    const char *K_INNER_DEBUG = "DispatchFFNCombineW4A8 Tiling Debug";
    constexpr uint32_t ATTR_GROUP_INDEX = 0;
    constexpr uint32_t ATTR_MAX_OUTPUT_SIZE_INDEX = 1;
    constexpr uint32_t ATTR_WEIGHT_NZ = 3;
    constexpr uint32_t ATTR_SWIGLU_LIMIT = 4;
    constexpr uint32_t ATTR_WORLD_SIZE_INDEX = 5;
    constexpr int64_t MAX_WORLD_SIZE = 768;
    constexpr uint64_t INIT_TILINGKEY = 1000000;
    constexpr uint64_t TILINGKEY_PANEL_B = 2U;
    constexpr uint64_t TILINGKEY_WEIGHT_NZ = 10;
    constexpr uint32_t X_INDEX = 0;
    constexpr uint32_t WEIGHT_INDEX = 1;
    constexpr uint32_t WEIGHT2_INDEX = 2;
    constexpr uint32_t EXPERTID_INDEX = 3;
    constexpr uint32_t X_ACTIVE_MASK_INDEX = 9;
    constexpr uint32_t BLOCK_NUM = 20;
    constexpr uint32_t SYSTEM_NEED_WORKSPACE = 16 * 1024 * 1024;
}

namespace optiling {

static ge::graphStatus DispatchFFNCombineW4A8CheckAttrAndSetTiling(gert::TilingContext *context, DispatchFFNCombineW4A8Info& info)
{
    auto attrs = context->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, OP_LOGE(K_INNER_DEBUG, "attrs is null."), return ge::GRAPH_FAILED);

    auto groupPtr = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_GROUP_INDEX));
    auto maxOutputSizePtr = attrs->GetAttrPointer<int>(ATTR_MAX_OUTPUT_SIZE_INDEX);
    auto weight_nz = attrs->GetAttrPointer<bool>(ATTR_WEIGHT_NZ);
    auto swiglu_limit = attrs->GetAttrPointer<float>(ATTR_SWIGLU_LIMIT);
    OP_TILING_CHECK(groupPtr == nullptr || strlen(groupPtr) == 0,
    OP_LOGE(K_INNER_DEBUG, "group is invalid."), return GRAPH_FAILED);

    OP_TILING_CHECK(weight_nz == nullptr,
        OP_LOGE(K_INNER_DEBUG, "weight_nz is invalid."), return GRAPH_FAILED);

    info.maxOutputSize = *maxOutputSizePtr;
    info.isWeightNz = *weight_nz;
    info.swigluLimit = swiglu_limit != nullptr ? *swiglu_limit : 0.0f;

    auto worldSizePtr = attrs->GetAttrPointer<int64_t>(static_cast<int>(ATTR_WORLD_SIZE_INDEX));
    OP_TILING_CHECK(worldSizePtr == nullptr || *worldSizePtr <= 0 || *worldSizePtr > MAX_WORLD_SIZE,
        OP_LOGE(K_INNER_DEBUG, "worldSize is invalid, expect (0, %lld], but is %lld.",
            static_cast<long long>(MAX_WORLD_SIZE),
            worldSizePtr == nullptr ? 0L : static_cast<long long>(*worldSizePtr)), return ge::GRAPH_FAILED);
    info.worldSize = static_cast<uint32_t>(*worldSizePtr);

    OP_LOGD(K_INNER_DEBUG, "maxOutputSize=%d ", info.maxOutputSize);
    OP_LOGD(K_INNER_DEBUG, "rankSize=%d ", info.worldSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DispatchFFNCombineW4A8CheckShapeAndSetTiling(gert::TilingContext *context, DispatchFFNCombineW4A8Info &info)
{
    const gert::StorageShape *aStorageShape = context->GetInputShape(X_INDEX);
    OP_TILING_CHECK(aStorageShape == nullptr || aStorageShape->GetOriginShape().GetDimNum() != 2,
                    OP_LOGE(K_INNER_DEBUG, "Expected a two-dimensional input"), return ge::GRAPH_FAILED);
    auto expertIdxTensor = context->GetDynamicInputTensor(EXPERTID_INDEX, 0);
    uint32_t M = aStorageShape->GetStorageShape().GetDim(0);
    uint32_t K = aStorageShape->GetStorageShape().GetDim(1);

    auto wTensor = context->GetDynamicInputTensor(WEIGHT_INDEX, 0);
    auto w2 = context->GetDynamicInputTensor(WEIGHT2_INDEX, 0);
    OP_TILING_CHECK(wTensor == nullptr || w2 == nullptr, OP_LOGE(K_INNER_DEBUG, "Both weights are required"),
                    return ge::GRAPH_FAILED);
    const uint32_t listLen = context->GetIrInputInstanceInfo(WEIGHT_INDEX)->GetInstanceNum();

    // Use logical INT32 shapes. The physical NZ dimensions describe byte blocks.
    const auto &w13Shape = wTensor->GetOriginShape();
    const auto &w2Shape = w2->GetOriginShape();
    const auto rank = w13Shape.GetDimNum();
    const bool stacked = listLen == 1;
    const auto baseRank = stacked ? 3U : 2U;
    OP_TILING_CHECK((rank != baseRank && rank != baseRank + 1) || w2Shape.GetDimNum() != rank ||
                    wTensor->GetDataType() != w2->GetDataType() ||
                    context->GetIrInputInstanceInfo(WEIGHT2_INDEX)->GetInstanceNum() != listLen ||
                    (stacked && (w13Shape.GetDim(0) <= 0 || w13Shape.GetDim(0) != w2Shape.GetDim(0))),
                    OP_LOGE(K_INNER_DEBUG, "Invalid W4A8 weight pair"), return ge::GRAPH_FAILED);

    // Legacy per-expert tensors may have a leading 1. W13 has at least two panels.
    info.isTransposeB = rank == baseRank + 1 && (stacked || w13Shape.GetDim(0) != 1);
    uint32_t N;
    if (info.isTransposeB) {
        const auto panels = w13Shape.GetDim(rank - 3);
        OP_TILING_CHECK(!info.isWeightNz || wTensor->GetDataType() != ge::DT_INT32 ||
                        panels <= 0 || panels > UINT32_MAX / W4A8_PANEL_N || panels % 2 != 0 ||
                        K == 0 || K % W4A8_PANEL_N != 0 ||
                        w13Shape.GetDim(rank - 2) != W4A8_PANEL_N || w13Shape.GetDim(rank - 1) != K / 8 ||
                        w2Shape.GetDim(rank - 3) != K / W4A8_PANEL_N || w2Shape.GetDim(rank - 2) != W4A8_PANEL_N ||
                        w2Shape.GetDim(rank - 1) != panels * (W4A8_PANEL_N / 16),
                        OP_LOGE(K_INNER_DEBUG, "Invalid W4A8 panel shape"), return ge::GRAPH_FAILED);
        N = panels * W4A8_PANEL_N;
    } else if (wTensor->GetDataType() == ge::DT_INT32) {
        const auto packedN = w13Shape.GetDim(rank - 1);
        OP_TILING_CHECK((!stacked && rank == 3 && w2Shape.GetDim(0) != 1) ||
                        packedN <= 0 || packedN > UINT32_MAX / 8 || K == 0 || K % 8 != 0 ||
                        w13Shape.GetDim(rank - 2) != K || w2Shape.GetDim(rank - 1) != K / 8 ||
                        w2Shape.GetDim(rank - 2) != packedN * 4,
                        OP_LOGE(K_INNER_DEBUG, "Invalid W4A8 weight shape"), return ge::GRAPH_FAILED);
        N = packedN * 8;
    } else {
        N = wTensor->GetStorageShape().GetDim(rank - 1);
    }

    uint32_t topK = expertIdxTensor->GetStorageShape().GetDim(1);
    uint32_t expertPerRank = stacked ? w13Shape.GetDim(0) : listLen;

    info.M = M;
    info.N = N;
    info.K = K;
    info.expertPerRank = expertPerRank;
    info.topK = topK;
    info.listLen = listLen;
    OP_LOGD(K_INNER_DEBUG, "M=%d ", info.M);
    OP_LOGD(K_INNER_DEBUG, "K=%d ", info.K);
    OP_LOGD(K_INNER_DEBUG, "N=%d ", info.N);
    OP_LOGD(K_INNER_DEBUG, "expertPerRank=%d ", info.expertPerRank);
    OP_LOGD(K_INNER_DEBUG, "topK=%d ", info.topK);
    OP_LOGD(K_INNER_DEBUG, "listLen=%d ", info.listLen);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DispatchFFNCombineW4A8GetPlatformInfoAndSetTiling(gert::TilingContext *context, DispatchFFNCombineW4A8Info& info)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0U;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    info.aivNum = aivNum;
    info.totalUbSize = ubSize;

    OP_LOGD(K_INNER_DEBUG, "aivNum=%d", info.aivNum);
    OP_LOGD(K_INNER_DEBUG, "ubSize=%lu", info.totalUbSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckXActiveMaskShape(gert::TilingContext *context, const char *nodeName, DispatchFFNCombineW4A8Info &info)
{
    const gert::StorageShape* xActiveMaskStorageShape = context->GetOptionalInputShape(X_ACTIVE_MASK_INDEX);
    if (xActiveMaskStorageShape != nullptr) {
        OP_TILING_CHECK(xActiveMaskStorageShape->GetStorageShape().GetDimNum() != 1,
            OP_LOGE(nodeName, "xActiveMask shape dims must be 1, but current dim num is %lu.",
                xActiveMaskStorageShape->GetStorageShape().GetDimNum()), return ge::GRAPH_FAILED);
        const int64_t xActiveMaskDim0 = xActiveMaskStorageShape->GetStorageShape().GetDim(0);
        OP_TILING_CHECK(xActiveMaskDim0 != static_cast<int64_t>(info.M),
            OP_LOGE(nodeName, "xActiveMask Dim0 must be M(%u), but current dim is %lu.", info.M, xActiveMaskDim0),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

void SetTilingData(CoCTiling &cocTilingData, DispatchFFNCombineW4A8Info &info)
{
    cocTilingData.m0 = 128;
    cocTilingData.k0 = 256;
    cocTilingData.n0 = 256;
    cocTilingData.swizzleDirect = 1;
    cocTilingData.swizzleOffset = 7;
    cocTilingData.ubMoveNum = 16 * 1024;
    cocTilingData.pValue = 1;
    cocTilingData.commNpuSplit = info.worldSize;
    cocTilingData.commDataSplit = 1;
    cocTilingData.lenPerLoop = cocTilingData.m0 * cocTilingData.n0 / 2;
}

static ge::graphStatus DispatchFFNCombineW4A8TilingFuncImpl(gert::TilingContext *context)
{
    const char *nodeName = context->GetNodeName();
    OP_LOGI(nodeName, "Enter DispatchFFNCombineW4A8 tiling func.");

    // 1. tilingData
    DispatchFFNCombineW4A8TilingData *tilingData = context->GetTilingData<DispatchFFNCombineW4A8TilingData>();
    OP_TILING_CHECK(tilingData == nullptr, OP_LOGE(nodeName, "tilingData is nullptr."),
        return ge::GRAPH_FAILED);
    OP_LOGI(nodeName, "DispatchFFNCombineW4A8 get tilingData.");
    DispatchFFNCombineW4A8Info& info = tilingData->dispatchFFNCombineW4A8Info;
    OP_LOGI(nodeName, "DispatchFFNCombineW4A8 get tilingData info.");

    OP_TILING_CHECK(DispatchFFNCombineW4A8CheckAttrAndSetTiling(context, info) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "DispatchFFNCombineW4A8 CheckAttrAndSetTiling Failed"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(DispatchFFNCombineW4A8CheckShapeAndSetTiling(context, info) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "DispatchFFNCombineW4A8 CheckShapeAndSetTiling Failed"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(DispatchFFNCombineW4A8GetPlatformInfoAndSetTiling(context, info) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "DispatchFFNCombineW4A8 GetPlatformInfoAndSetTiling Failed"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(CheckXActiveMaskShape(context, nodeName, info) != ge::GRAPH_SUCCESS,
        OP_LOGE(context->GetNodeName(), "DispatchFFNCombineW4A8 CheckXActiveMaskShape Failed"),
        return ge::GRAPH_FAILED);

    SetTilingData(tilingData->cocTiling, info);

    // 2. set blockDim
    uint32_t blockDim = 1U;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto aicNum = ascendcPlatform.GetCoreNumAic();
    auto aivNum = ascendcPlatform.GetCoreNumAiv();
    blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);
    context->SetBlockDim(blockDim);

    // 3. set tilingKey
    uint64_t tilingKey = INIT_TILINGKEY;
    tilingKey += info.isTransposeB ? TILINGKEY_PANEL_B : 0;
    tilingKey += info.isWeightNz ? TILINGKEY_WEIGHT_NZ : 0;
    context->SetTilingKey(tilingKey);

    OP_LOGD(K_INNER_DEBUG, "tilingKey=%d", tilingKey);

    optiling::MoeInitRoutingQuantV2TilingBase moeInitRoutingQuantV2TilingBase;
    int64_t inuptXDtypeSize = sizeof(int16_t);
    int64_t scaleDim0 = 0;
    int64_t ubSize = 196352;
    int64_t expertCapacity = 0;
    int64_t expertNum = info.expertPerRank * info.worldSize + 1;
    int64_t activeNum = info.M * info.topK;
    int64_t dropPadMode = 0;
    int64_t expertTokensCountOrCumsumFlag = 2;
    bool expertTokensBeforeCapacityFlag = false;
    int64_t quantMode = 1;
    uint32_t aivNumInitRouting = 2 * BLOCK_NUM;
    moeInitRoutingQuantV2TilingBase.DoTiling(info.M, info.K, info.topK, expertCapacity, expertNum, activeNum, dropPadMode,
        expertTokensCountOrCumsumFlag, expertTokensBeforeCapacityFlag, inuptXDtypeSize, quantMode, scaleDim0, aivNumInitRouting, ubSize);
    uint64_t initRoutingQuantTilingKey = moeInitRoutingQuantV2TilingBase.tilingKey_;
    size_t initRoutingWorkspace = moeInitRoutingQuantV2TilingBase.workspaceSize_;

    tilingData->cocTiling.moeInitRoutingQuantV2TilingData = moeInitRoutingQuantV2TilingBase.quantTilingData;
    tilingData->cocTiling.moeInitRoutingQuantV2TilingData.vbsComputeParamsOp = moeInitRoutingQuantV2TilingBase.quantTilingData.vbsComputeParamsOp;
    tilingData->cocTiling.moeInitRoutingQuantV2TilingData.vmsMiddleComputeParamsOp = moeInitRoutingQuantV2TilingBase.quantTilingData.vmsMiddleComputeParamsOp;
    tilingData->cocTiling.moeInitRoutingQuantV2TilingData.sortOutComputeParamsOp = moeInitRoutingQuantV2TilingBase.quantTilingData.sortOutComputeParamsOp;
    tilingData->cocTiling.moeInitRoutingQuantV2TilingData.srcToDstComputeParamsOp = moeInitRoutingQuantV2TilingBase.quantTilingData.srcToDstComputeParamsOp;
    tilingData->cocTiling.moeInitRoutingQuantV2TilingData.srcToDstCapacityComputeParamsOp = moeInitRoutingQuantV2TilingBase.quantTilingData.srcToDstCapacityComputeParamsOp;
    tilingData->cocTiling.moeInitRoutingQuantV2TilingData.gatherOutComputeParamsOp = moeInitRoutingQuantV2TilingBase.quantTilingData.gatherOutComputeParamsOp;
    tilingData->cocTiling.initRoutingQuantTilingKey = initRoutingQuantTilingKey;
    // OP_LOGE(initRoutingTilingKey, " initRoutingTilingKey.");
    OP_LOGD(K_INNER_DEBUG, "tilingKey=%ld", initRoutingQuantTilingKey);

    // 4. workspace
    size_t *workSpaces = context->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workSpaces == nullptr, OP_LOGE(nodeName, "workSpaces is nullptr."),
        return ge::GRAPH_FAILED);

    uint32_t n2 = info.K;
    uint32_t k2 = info.N / 2;

    // ptrC/ptrC2 alias reuse: allocate max(N, n2), not N + n2
    // ptrA1Int4/ptrA2Int4 alias reuse: allocate max(K, k2), not K + k2
    // (lifetimes separated by SyncAll barrier after GMM1 loop, same pattern as W8A8 ptrA/ptrPermutedToken)
    uint64_t cocWorkspace = (info.M + 256 - 1) / 256 * 256 * info.topK * sizeof(int32_t) +
                            info.worldSize * info.worldSize * info.expertPerRank * sizeof(int32_t) * 2 +
                            info.maxOutputSize * sizeof(float) * 2 +
                            info.maxOutputSize * std::max(info.N, n2) * sizeof(int16_t) * 2 +
                            info.maxOutputSize * std::max(info.K, k2) +
                            info.worldSize * sizeof(int32_t) * 16;

    workSpaces[0] = SYSTEM_NEED_WORKSPACE + std::max(cocWorkspace, initRoutingWorkspace);


    // 5. communication
    auto attrs = context->GetAttrs();
    auto group = attrs->GetAttrPointer<char>(static_cast<int>(ATTR_GROUP_INDEX));
    uint32_t opType = 8U;
    std::string algConfig = "AlltoAll=level0:fullmesh;level1:pairwise";
    AscendC::Mc2CcTilingConfig mc2CcTilingConfig(group, opType, algConfig);
    mc2CcTilingConfig.GetTiling(tilingData->mc2InitTiling);
    mc2CcTilingConfig.GetTiling(tilingData->mc2CcTiling);

    OP_LOGI(nodeName, "Leave DispatchFFNCombineW4A8 tiling func.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DispatchFFNCombineW4A8TilingFunc(gert::TilingContext* context)
{
    return DispatchFFNCombineW4A8TilingFuncImpl(context);
}

struct DispatchFFNCombineW4A8CompileInfo {};
ge::graphStatus TilingParseForDispatchFFNCombineW4A8(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DispatchFFNCombineW4A8)
    .Tiling(DispatchFFNCombineW4A8TilingFunc)
    .TilingParse<DispatchFFNCombineW4A8CompileInfo>(TilingParseForDispatchFFNCombineW4A8);
} // namespace optiling