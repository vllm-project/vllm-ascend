/**
 * Copyright (c) 2025-2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file gdn_fused_recurrent_quant_tiling.cpp
 * \brief Host tiling for the fused int8 GDN decode recurrent operator.
 *
 * The UB budget below MUST stay in sync with RGDRQ::InitLocalBuffers
 * (op_kernel/gdn_fused_recurrent_quant.h):
 *
 *   per vStep row of alignK columns (bytes):
 *     tmpBuff:  delta 4 + attn 4 + rowTmp 4
 *               + stateInUb 4*alignK + broadTmpInUb 4*alignK
 *               + quantTmpInUb 4*alignK + maskUb 1*alignK
 *     queues :  stateIn 1*alignK + stateOut 2*1*alignK
 *               + scaleIn 4 + scaleOut 2*4 + attnOut 2*2
 *     total  :  16*alignK + 28
 *   fixed (vStep independent):
 *     queues :  q 8*alignK*2 + k 8*alignK*2 + v 8*alignV*2 + beta 8*Nv*2
 *               [+ gama 8*Nv*4 + gamaK 8*alignK*4 when present]
 *     tmpBuff:  vInUb 8*alignV*4 + qInUb 8*alignK*4 + kInUb 8*alignK*4
 *               + betaInUb ceil(8*Nv/16)*16*4
 */
#include <cstring>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/gdn_fused_recurrent_quant_struct.h"

using namespace GdnFusedRecurrentQuant;

namespace {
constexpr uint64_t MAX_MTP = 8;
constexpr uint64_t BF16_NUM_PER_BLOCK = 16;
constexpr size_t QUERY_INDEX = 0;
constexpr size_t KEY_INDEX = 1;
constexpr size_t VALUE_INDEX = 2;
constexpr size_t BETA_INDEX = 3;
constexpr size_t STATE_INDEX = 4;
constexpr size_t STATE_SCALE_INDEX = 5;
constexpr size_t CUSEQLENS_INDEX = 6;
constexpr size_t SSM_STATE_INDICES_INDEX = 7;
constexpr size_t G_INDEX = 8;
constexpr size_t GK_INDEX = 9;
constexpr size_t ACC_TOKENS_INDEX = 10;
constexpr uint64_t UB_MARGIN_BYTES = 2048; // InitBuffer alignment slack
constexpr uint64_t SYS_WORKSPACE_SIZE = 16777216; // 16M, mirrors the vendor tiling

inline uint64_t CeilDiv(uint64_t a, uint64_t b)
{
    return (a + b - 1) / b;
}

inline uint64_t CeilAlign(uint64_t value, uint64_t alignment)
{
    return CeilDiv(value, alignment) * alignment;
}
} // namespace

static ge::graphStatus GdnFusedRecurrentQuantTilingFunc(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto queryShapePtr = context->GetInputShape(QUERY_INDEX);
    auto keyShapePtr = context->GetInputShape(KEY_INDEX);
    auto valueShapePtr = context->GetInputShape(VALUE_INDEX);
    auto stateShapePtr = context->GetInputShape(STATE_INDEX);
    auto scaleShapePtr = context->GetInputShape(STATE_SCALE_INDEX);
    auto cuSeqlensShapePtr = context->GetInputShape(CUSEQLENS_INDEX);
    auto indicesShapePtr = context->GetInputShape(SSM_STATE_INDICES_INDEX);
    if (queryShapePtr == nullptr || keyShapePtr == nullptr || valueShapePtr == nullptr || stateShapePtr == nullptr ||
        scaleShapePtr == nullptr || cuSeqlensShapePtr == nullptr || indicesShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape &queryShape = queryShapePtr->GetStorageShape();
    const gert::Shape &keyShape = keyShapePtr->GetStorageShape();
    const gert::Shape &valueShape = valueShapePtr->GetStorageShape();
    const gert::Shape &stateShape = stateShapePtr->GetStorageShape();
    const gert::Shape &scaleShape = scaleShapePtr->GetStorageShape();
    const gert::Shape &cuSeqlensShape = cuSeqlensShapePtr->GetStorageShape();
    const gert::Shape &indicesShape = indicesShapePtr->GetStorageShape();

    // ---- shape contract -------------------------------------------------
    if (queryShape.GetDimNum() != 3 || keyShape.GetDimNum() != 3 || valueShape.GetDimNum() != 3 ||
        stateShape.GetDimNum() != 4 || scaleShape.GetDimNum() != 4 || cuSeqlensShape.GetDimNum() != 1 ||
        indicesShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const int64_t t = queryShape.GetDim(0);
    const int64_t nk = queryShape.GetDim(1);
    const int64_t dk = queryShape.GetDim(2);
    const int64_t nv = valueShape.GetDim(1);
    const int64_t dv = valueShape.GetDim(2);
    const int64_t sBlockNum = stateShape.GetDim(0);
    const int64_t b = cuSeqlensShape.GetDim(0) - 1;
    if (t <= 0 || nk <= 0 || dk <= 0 || nv <= 0 || dv <= 0 || sBlockNum <= 0 || b <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (t != keyShape.GetDim(0) || t != valueShape.GetDim(0) || t != indicesShape.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }
    if (nk != keyShape.GetDim(1) || dk != keyShape.GetDim(2) || nv != valueShape.GetDim(1) ||
        dv != valueShape.GetDim(2)) {
        return ge::GRAPH_FAILED;
    }
    if (stateShape.GetDim(1) != nv || stateShape.GetDim(2) != dv || stateShape.GetDim(3) != dk) {
        return ge::GRAPH_FAILED;
    }
    if (scaleShape.GetDim(0) != sBlockNum || scaleShape.GetDim(1) != nv || scaleShape.GetDim(2) != dv ||
        scaleShape.GetDim(3) != 1) {
        return ge::GRAPH_FAILED;
    }
    if (nv % nk != 0) {
        return ge::GRAPH_FAILED;
    }

    GdnFusedRecurrentQuantTilingData tilingData;
    (void)memset_s(&tilingData, sizeof(tilingData), 0, sizeof(tilingData));
    tilingData.t = static_cast<uint32_t>(t);
    tilingData.nk = static_cast<uint32_t>(nk);
    tilingData.dk = static_cast<uint32_t>(dk);
    tilingData.nv = static_cast<uint32_t>(nv);
    tilingData.dv = static_cast<uint32_t>(dv);
    tilingData.sBlockNum = static_cast<uint32_t>(sBlockNum);
    tilingData.b = static_cast<uint32_t>(b);
    tilingData.stateStride0 = static_cast<uint32_t>(nv * dv * dk);
    tilingData.stateStride1 = static_cast<uint32_t>(dv * dk);
    tilingData.stateStride2 = static_cast<uint32_t>(dk);
    tilingData.scaleStride0 = static_cast<uint32_t>(nv * dv);
    tilingData.scaleStride1 = static_cast<uint32_t>(dv);
    tilingData.scaleStride2 = 1;

    // ---- attrs / optional inputs ---------------------------------------
    auto attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < 1) {
        tilingData.scale = 1.0f;
    } else {
        auto scalePtr = attrs->GetAttrPointer<float>(0);
        tilingData.scale = (scalePtr == nullptr) ? 1.0f : *scalePtr;
    }
    tilingData.hasGama = (context->GetOptionalInputDesc(G_INDEX) != nullptr) ? 1 : 0;
    tilingData.hasGamaK = (context->GetOptionalInputDesc(GK_INDEX) != nullptr) ? 1 : 0;
    tilingData.hasAcceptedTokens = (context->GetOptionalInputDesc(ACC_TOKENS_INDEX) != nullptr) ? 1 : 0;

    // ---- platform --------------------------------------------------------
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t aivNum = static_cast<uint64_t>(platformInfo.GetCoreNumAiv());
    uint64_t ubSize = 0;
    platformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (aivNum == 0 || ubSize == 0) {
        return ge::GRAPH_FAILED;
    }

    // ---- UB budget (must mirror RGDRQ::InitLocalBuffers) ------------------
    // vStep MUST be a multiple of 8 (8 fp32 rows = 32B) so that every
    // GetWithOffset region inside tmpBuff stays 32B-aligned; otherwise VEC
    // instructions fault with "UB address not aligned" (507035).
    const uint64_t alignK = CeilDiv(static_cast<uint64_t>(dk), BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
    const uint64_t alignV = CeilDiv(static_cast<uint64_t>(dv), BF16_NUM_PER_BLOCK) * BF16_NUM_PER_BLOCK;
    // Exact mirror of the kernel's UB allocations for a candidate vStep.
    // EVERY region below exists in InitLocalBuffers; sizes must stay in lock
    // step with that function (an under-count makes GetWithOffset hand out
    // regions past the InitBuffer end and silently corrupts neighbours).
    auto fixedBytesFor = [&](uint64_t vs) {
        const uint64_t padRows = CeilDiv(vs, 64) * 64;          // RGDRQPadRows(vStep)
        const uint64_t padBetaGamma = CeilDiv(8 * nv, 64) * 64; // RGDRQPadRows(MAX_MTP * Nv)
        const uint64_t queues =
            32 * alignK                                     // qInQueue (2 * MAX_MTP * alignK * 2B)
            + 32 * alignK                                   // kInQueue
            + 32 * alignV                                   // vInQueue
            + (tilingData.hasGama ? 2 * padBetaGamma * 4 : 0) // gamaInQueue
            + (tilingData.hasGamaK ? 64 * alignK : 0)       // gamaKInQueue
            + 2 * padBetaGamma * 2                          // betaInQueue
            + 2 * padRows * 2                               // attnOutQueue (n=2)
            + 2 * padRows * 4                               // scaleOutQueue (n=2)
            + 2 * 64;                                       // stateOutQueue +64B pad per slot
        const uint64_t tmpFixed =
            3 * padRows * 4                                 // delta/attn/rowTmp row-scratch pads
            + 3 * 256                                       // 6.2 requant constant rows (zero, +-0.5)
            + 32 * alignV                                   // vInUb
            + 32 * alignK + 32 * alignK                     // qInUb / kInUb
            + CeilDiv(8 * nv, 64) * 64 * 4;                 // betaInUb
        return queues + tmpFixed + UB_MARGIN_BYTES;
    };
    // per vStep row (exact mirror):
    //   tmpBuff: stateInUb/broadTmpInUb/quantTmpInUb 4*alignK each + maskUb 1*alignK
    //   queues : stateIn 2*alignK (BUFFER_NUM=2) + stateOut 2*alignK (n=2) + scaleIn 2*4B
    const uint64_t perRowBytes = 17 * alignK + 8;
    // Fit-first: prefer one full 64-row chunk (vStep = min(dv, 64)); shrink by
    // 8 rows only when the exact UB mirror does not fit.  The old grow-from-
    // estimate formula under-counted the fixed pads and silently degraded
    // dv=64/128 to 2-3 row chunks, exposing a separate multi-chunk defect.
    uint64_t vStep = CeilAlign(dv < 64 ? static_cast<uint64_t>(dv) : 64, static_cast<uint64_t>(8));
    if (vStep == 0) {
        vStep = 8;
    }
    while (vStep >= 8 && fixedBytesFor(vStep) + perRowBytes * vStep > ubSize) {
        vStep -= 8;
    }
    if (vStep < 8) {
        // same rejection as the vendor tiling: shape too big for one v-core
        return ge::GRAPH_FAILED;
    }

    tilingData.vectorCoreNum = static_cast<uint32_t>(aivNum);
    tilingData.ubCalSize = static_cast<uint32_t>(vStep * alignK * 4);
    // exact kernel tmpBuff size: per row 13 * alignK (stateIn/broadTmp/quantTmp
    // fp32 + maskUb) plus fixed 3 * 256B row-scratch pads (RGDRQPadRows, valid
    // while vStep <= 64) + 3 * 256B hoisted requant constant rows (6.2:
    // conZeroUb/conPosHalfUb/conNegHalfUb, read via rep-stride-0 broadcast)
    // + vInUb + qInUb + kInUb + betaInUb.
    tilingData.ubRestBytes = static_cast<uint32_t>(
        vStep * 13 * alignK + 768 + 768 + 32 * alignV + 64 * alignK + CeilDiv(8 * nv, 64) * 64 * 4);
    tilingData.vStep = static_cast<uint32_t>(vStep);
    // int8 state/scale queues are small; always double-buffer the outputs.
    tilingData.stateOutBufferNum = 2;
    tilingData.attnOutBufferNum = 2;

    // ---- publish ----------------------------------------------------------
    context->SetBlockDim(tilingData.vectorCoreNum);
    context->SetTilingKey(0);
    auto rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    errno_t ret = memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &tilingData,
                           sizeof(tilingData));
    if (ret != EOK) {
        return ge::GRAPH_FAILED;
    }
    rawTilingData->SetDataSize(sizeof(tilingData));
    size_t *workspaces = context->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GdnFusedRecurrentQuant).Tiling(GdnFusedRecurrentQuantTilingFunc);
