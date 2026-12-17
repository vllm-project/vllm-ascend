/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <cstring>
#include <register/op_impl_registry.h>

#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/symm_unpermute_rs_add_tiling.h"

namespace optiling {
namespace {

constexpr size_t INPUT_PERMUTED = 0;
constexpr size_t INPUT_INDICES = 1;
constexpr size_t INPUT_PROBS = 2;
constexpr size_t INPUT_SHARED = 3;
constexpr size_t INPUT_SHARED_READY_FLAG = 4;

constexpr size_t ATTR_PEER_PTRS = 0;
constexpr size_t ATTR_RANK_IDX = 1;
constexpr size_t ATTR_NUM_RANKS = 2;
constexpr size_t ATTR_M_PAD = 3;
constexpr size_t ATTR_M_LOC = 4;
constexpr size_t ATTR_MAX_M_PAD = 5;
constexpr size_t ATTR_NUM_BLOCKS = 6;

struct SymmUnpermuteRsAddCompileInfo {};

} // namespace

ge::graphStatus Tiling4SymmUnpermuteRsAdd(gert::TilingContext* context)
{
    const auto* permShape = context->GetInputShape(INPUT_PERMUTED);
    const auto* idxShape = context->GetInputShape(INPUT_INDICES);
    const auto* probsShape = context->GetInputShape(INPUT_PROBS);
    const auto* attrs = context->GetAttrs();
    if (permShape == nullptr || idxShape == nullptr || probsShape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto* peerPtrsAttr = attrs->GetListInt(ATTR_PEER_PTRS);
    const auto* rankIdxAttr = attrs->GetInt(ATTR_RANK_IDX);
    const auto* numRanksAttr = attrs->GetInt(ATTR_NUM_RANKS);
    const auto* mPadAttr = attrs->GetInt(ATTR_M_PAD);
    const auto* mLocAttr = attrs->GetInt(ATTR_M_LOC);
    const auto* maxMPadAttr = attrs->GetInt(ATTR_MAX_M_PAD);
    const auto* numBlocksAttr = attrs->GetInt(ATTR_NUM_BLOCKS);
    if (peerPtrsAttr == nullptr || rankIdxAttr == nullptr || numRanksAttr == nullptr ||
        mPadAttr == nullptr || mLocAttr == nullptr || maxMPadAttr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const int64_t numRanks = *numRanksAttr;
    const int64_t rankIdx = *rankIdxAttr;
    const int64_t mPad = *mPadAttr;
    const int64_t mLoc = *mLocAttr;
    const int64_t maxMPad = *maxMPadAttr;
    const int64_t numBlocks = (numBlocksAttr != nullptr && *numBlocksAttr > 0) ? *numBlocksAttr : 64;

    if (numRanks <= 0 || numRanks > 8 || rankIdx < 0 || rankIdx >= numRanks ||
        static_cast<int64_t>(peerPtrsAttr->GetSize()) != numRanks ||
        mPad <= 0 || mPad > maxMPad || mLoc < 0 || mLoc > mPad ||
        numBlocks <= 0 || numBlocks > 64) {
        return ge::GRAPH_FAILED;
    }

    const auto& permOrigin = permShape->GetOriginShape();
    const auto& probsOrigin = probsShape->GetOriginShape();
    if (permOrigin.GetDimNum() != 2 || probsOrigin.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t hidden = permOrigin.GetDim(1);
    const int64_t topK = probsOrigin.GetDim(1);
    if (hidden <= 0 || hidden > 5120 || (hidden % 128) != 0 || topK < 1 || topK > 16) {
        return ge::GRAPH_FAILED;
    }

    SymmUnpermuteRsAddTilingData tiling = {};
    for (int64_t r = 0; r < numRanks; ++r) {
        tiling.peer_ptrs[r] = static_cast<uint64_t>(peerPtrsAttr->GetData()[r]);
    }
    tiling.rank_idx = static_cast<uint32_t>(rankIdx);
    tiling.num_ranks = static_cast<uint32_t>(numRanks);
    tiling.m_pad = static_cast<uint32_t>(mPad);
    tiling.m_loc = static_cast<uint32_t>(mLoc);
    tiling.hidden = static_cast<uint32_t>(hidden);
    tiling.top_k = static_cast<uint32_t>(topK);
    tiling.max_m_pad = static_cast<uint32_t>(maxMPad);
    const bool hasShared = (context->GetOptionalInputDesc(INPUT_SHARED) != nullptr) && (mLoc > 0);
    const bool hasSharedReadyFlag = hasShared &&
        (context->GetOptionalInputDesc(INPUT_SHARED_READY_FLAG) != nullptr);
    tiling.has_shared_out = (hasShared ? 1u : 0u) | (hasSharedReadyFlag ? 2u : 0u);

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

ge::graphStatus TilingPrepare4SymmUnpermuteRsAdd(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SymmUnpermuteRsAdd)
    .Tiling(Tiling4SymmUnpermuteRsAdd)
    .TilingParse<SymmUnpermuteRsAddCompileInfo>(TilingPrepare4SymmUnpermuteRsAdd);

} // namespace optiling
