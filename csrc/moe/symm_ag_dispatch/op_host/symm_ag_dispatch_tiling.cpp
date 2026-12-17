/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <register/op_impl_registry.h>

#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/symm_ag_dispatch_tiling.h"

namespace optiling {
namespace {

constexpr size_t ATTR_PEER_PTRS = 0;
constexpr size_t ATTR_RANK_IDX = 1;
constexpr size_t ATTR_NUM_RANKS = 2;
constexpr size_t ATTR_M_PAD = 3;
constexpr size_t ATTR_M_LOC = 4;
constexpr size_t ATTR_NUM_EXPERTS = 5;
constexpr size_t ATTR_MAX_M_PAD = 6;
constexpr size_t ATTR_NUM_BLOCKS = 7;

struct SymmAgDispatchCompileInfo {};

}  // namespace

ge::graphStatus Tiling4SymmAgDispatch(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    const auto* idsShape = context->GetInputShape(2);
    const auto* idsDesc = context->GetInputDesc(2);
    const auto* attrs = context->GetAttrs();
    if (xShape == nullptr || idsShape == nullptr || idsDesc == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto* peerPtrsAttr = attrs->GetListInt(ATTR_PEER_PTRS);
    const auto* rankIdxAttr = attrs->GetInt(ATTR_RANK_IDX);
    const auto* numRanksAttr = attrs->GetInt(ATTR_NUM_RANKS);
    const auto* mPadAttr = attrs->GetInt(ATTR_M_PAD);
    const auto* mLocAttr = attrs->GetInt(ATTR_M_LOC);
    const auto* numExpertsAttr = attrs->GetInt(ATTR_NUM_EXPERTS);
    const auto* maxMPadAttr = attrs->GetInt(ATTR_MAX_M_PAD);
    const auto* numBlocksAttr = attrs->GetInt(ATTR_NUM_BLOCKS);
    if (peerPtrsAttr == nullptr || rankIdxAttr == nullptr || numRanksAttr == nullptr ||
        mPadAttr == nullptr || mLocAttr == nullptr || numExpertsAttr == nullptr ||
        maxMPadAttr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t numRanks = *numRanksAttr;
    const int64_t rankIdx = *rankIdxAttr;
    const int64_t mPad = *mPadAttr;
    const int64_t mLoc = *mLocAttr;
    const int64_t numExperts = *numExpertsAttr;
    const int64_t maxMPad = *maxMPadAttr;
    const int64_t numBlocks = (numBlocksAttr != nullptr && *numBlocksAttr > 0) ? *numBlocksAttr : 64;

    if (numRanks <= 0 || numRanks > 8 || rankIdx < 0 || rankIdx >= numRanks ||
        static_cast<int64_t>(peerPtrsAttr->GetSize()) != numRanks ||
        mPad <= 0 || mPad > maxMPad || mLoc < 0 || mLoc > mPad ||
        numExperts <= 0 || numExperts > 512 || numBlocks < 4 || numBlocks > 64) {
        return ge::GRAPH_FAILED;
    }

    const auto& xOrigin = xShape->GetOriginShape();
    const auto& idsOrigin = idsShape->GetOriginShape();
    if (xOrigin.GetDimNum() != 2 || idsOrigin.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t hidden = xOrigin.GetDim(1);
    const int64_t topK = idsOrigin.GetDim(1);
    const int64_t totalPairs = numRanks * mPad * topK;
    if (hidden <= 0 || (hidden % 1024) != 0 || (hidden + hidden / 32) > 16384 ||
        topK <= 0 || topK > 16 || totalPairs <= 0 || totalPairs > 3072) {
        return ge::GRAPH_FAILED;
    }

    SymmAgDispatchTilingData tiling = {};
    for (int64_t r = 0; r < numRanks; ++r) {
        tiling.peer_ptrs[r] = static_cast<uint64_t>(peerPtrsAttr->GetData()[r]);
    }
    tiling.rank_idx = static_cast<uint32_t>(rankIdx);
    tiling.num_ranks = static_cast<uint32_t>(numRanks);
    tiling.m_pad = static_cast<uint32_t>(mPad);
    tiling.m_loc = static_cast<uint32_t>(mLoc);
    tiling.hidden = static_cast<uint32_t>(hidden);
    tiling.top_k = static_cast<uint32_t>(topK);
    tiling.num_experts = static_cast<uint32_t>(numExperts);
    tiling.max_m_pad = static_cast<uint32_t>(maxMPad);
    tiling.ids_is_int64 = (idsDesc->GetDataType() == ge::DT_INT64) ? 1u : 0u;
    tiling._pad = 0u;

    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->Append(tiling) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(0);
    context->SetBlockDim(static_cast<uint32_t>(numBlocks));
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4SymmAgDispatch(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SymmAgDispatch)
    .Tiling(Tiling4SymmAgDispatch)
    .TilingParse<SymmAgDispatchCompileInfo>(TilingPrepare4SymmAgDispatch);

}  // namespace optiling
