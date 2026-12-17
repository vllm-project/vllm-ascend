/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <register/op_impl_registry.h>

#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/tp_moe_fused_mlp_tiling.h"

namespace optiling {
namespace {

constexpr size_t INPUT_X = 0;
constexpr size_t INPUT_X_SF = 1;
constexpr size_t INPUT_EXPERT_TOKENS = 2;
constexpr size_t INPUT_W13 = 3;
constexpr size_t INPUT_W13_SF = 4;
constexpr size_t INPUT_W2 = 5;
constexpr size_t INPUT_W2_SF = 6;
constexpr size_t INPUT_INTER_FP8 = 7;
constexpr size_t INPUT_INTER_SF = 8;
constexpr size_t INPUT_META_BUF = 9;
constexpr size_t ATTR_ACTIVATION_CLAMP = 0;

constexpr int64_t SUPPORTED_HIDDEN = 5120;
constexpr int64_t MAX_EXPERTS = 512;
constexpr int64_t MIN_INTER_FP8_ELEMS = 2048LL * 5LL * 32LL * 64LL;
constexpr int64_t MIN_INTER_SF_ELEMS = 2048LL * 5LL * 64LL;
constexpr int64_t MIN_META_BUF_ELEMS = 230912LL;
constexpr uint32_t NUM_AIC_CORES = 32;

struct TpMoeFusedMlpCompileInfo {};

}  // namespace

ge::graphStatus Tiling4TpMoeFusedMlp(gert::TilingContext* context)
{
    const auto* xShape = context->GetInputShape(INPUT_X);
    const auto* xSfShape = context->GetInputShape(INPUT_X_SF);
    const auto* expShape = context->GetInputShape(INPUT_EXPERT_TOKENS);
    const auto* w13Shape = context->GetInputShape(INPUT_W13);
    const auto* w13SfShape = context->GetInputShape(INPUT_W13_SF);
    const auto* w2Shape = context->GetInputShape(INPUT_W2);
    const auto* w2SfShape = context->GetInputShape(INPUT_W2_SF);
    const auto* interFp8Shape = context->GetInputShape(INPUT_INTER_FP8);
    const auto* interSfShape = context->GetInputShape(INPUT_INTER_SF);
    const auto* metaBufShape = context->GetInputShape(INPUT_META_BUF);
    const auto* attrs = context->GetAttrs();
    if (xShape == nullptr || xSfShape == nullptr || expShape == nullptr ||
        w13Shape == nullptr || w13SfShape == nullptr || w2Shape == nullptr ||
        w2SfShape == nullptr || interFp8Shape == nullptr || interSfShape == nullptr ||
        metaBufShape == nullptr || attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& xOrigin = xShape->GetOriginShape();
    const auto& xSfOrigin = xSfShape->GetOriginShape();
    const auto& expOrigin = expShape->GetOriginShape();
    const auto& w13Origin = w13Shape->GetOriginShape();
    const auto& w13SfOrigin = w13SfShape->GetOriginShape();
    const auto& w2Origin = w2Shape->GetOriginShape();
    const auto& w2SfOrigin = w2SfShape->GetOriginShape();
    const auto& interFp8Origin = interFp8Shape->GetOriginShape();
    const auto& interSfOrigin = interSfShape->GetOriginShape();
    const auto& metaBufOrigin = metaBufShape->GetOriginShape();

    if (xOrigin.GetDimNum() != 2 || xSfOrigin.GetDimNum() != 2 ||
        expOrigin.GetDimNum() != 1 || w13Origin.GetDimNum() != 3 ||
        w13SfOrigin.GetDimNum() != 3 || w2Origin.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }

    const int64_t numTokens = xOrigin.GetDim(0);
    const int64_t hidden = xOrigin.GetDim(1);
    const int64_t numExperts = expOrigin.GetDim(0);
    const int64_t twoInter = w13Origin.GetDim(1);
    const int64_t inter = twoInter / 2;

    if (numTokens <= 0 || hidden != SUPPORTED_HIDDEN ||
        numExperts <= 0 || numExperts > MAX_EXPERTS ||
        inter != 288 || twoInter != 2 * inter) {
        return ge::GRAPH_FAILED;
    }

    if (xSfOrigin.GetDim(0) != numTokens || xSfOrigin.GetDim(1) != hidden / 64 ||
        w13Origin.GetDim(0) != numExperts || w13Origin.GetDim(2) != hidden / 2 ||
        w13SfOrigin.GetDim(0) != numExperts || w13SfOrigin.GetDim(1) != twoInter ||
        w13SfOrigin.GetDim(2) != hidden / 64 ||
        w2Origin.GetDim(0) != numExperts || w2Origin.GetDim(1) != hidden ||
        w2Origin.GetDim(2) != inter / 2 ||
        w2SfOrigin.GetShapeSize() != numExperts * 20LL * 5LL * 256LL) {
        return ge::GRAPH_FAILED;
    }

    if (interFp8Origin.GetShapeSize() < MIN_INTER_FP8_ELEMS ||
        interSfOrigin.GetShapeSize() < MIN_INTER_SF_ELEMS ||
        metaBufOrigin.GetShapeSize() < MIN_META_BUF_ELEMS) {
        return ge::GRAPH_FAILED;
    }

    const auto* clampAttr = attrs->GetFloat(ATTR_ACTIVATION_CLAMP);
    const float activationClamp = (clampAttr != nullptr) ? *clampAttr : 10.0f;

    TpMoeFusedMlpTilingData tiling = {};
    tiling.num_experts = static_cast<uint32_t>(numExperts);
    tiling.activation_clamp = activationClamp;
    tiling.hidden = static_cast<uint32_t>(hidden);
    tiling.inter = static_cast<uint32_t>(inter);

    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->Append(tiling) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(0ULL);
    context->SetBlockDim(NUM_AIC_CORES);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    context->GetWorkspaceSizes(1)[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4TpMoeFusedMlp(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(TpMoeFusedMlp)
    .Tiling(Tiling4TpMoeFusedMlp)
    .TilingParse<TpMoeFusedMlpCompileInfo>(TilingPrepare4TpMoeFusedMlp);

}  // namespace optiling
