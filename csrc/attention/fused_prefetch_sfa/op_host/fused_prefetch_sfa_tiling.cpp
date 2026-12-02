/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cstdint>
#include "fused_prefetch_sfa_tiling.h"
#include "../op_kernel/fused_prefetch_sfa_template_tiling_key.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

using namespace AscendC;
namespace optiling {
namespace {
constexpr size_t kFirstPrefetchAttr = 14;  // The QSFA attributes come first.
constexpr uint32_t kPackedBytes = 656;

struct PackedQsfaGeometry {
    uint32_t rows;
    uint32_t kvRows;
    uint32_t heads;
    uint32_t topk;
    float scale;
};

ge::graphStatus ParsePackedQsfa(const gert::TilingContext* context, PackedQsfaGeometry& geometry)
{
    QSFATilingInfo q;
    if (QSFAInfoParser(context).Parse(q) != ge::GRAPH_SUCCESS ||
        QSFATilingCheck(q).Process() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (!q.isA5 || q.qLayout != QSFALayout::TND || q.kvLayout != QSFALayout::TND ||
        q.inputQType != ge::DT_BF16 || q.inputKvType != ge::DT_FLOAT8_E4M3FN || q.outputType != ge::DT_BF16 ||
        q.qHeadDim != 576 || q.dSizeVInput != kPackedBytes || q.n2Size != 1 || q.bSize != 1 ||
        q.gSize == 0 || q.gSize > 64 || q.qTSize == 0 || q.qTSize > 1024 ||
        q.s2Size <= 0 || q.s2Size >= INT32_MAX || q.sparseBlockCount <= 0 || q.sparseBlockCount > INT32_MAX ||
        q.sparseBlockCount % 128 || q.sparseBlockSize != 1 || q.sparseMode != 0 ||
        q.attentionMode != 2 || q.keyQuantMode != 2 || q.valueQuantMode != 2 ||
        q.quantScaleRepoMode != 1 || q.tileSize != 128 || q.ropeHeadDim != 64 || q.returnSoftmaxLse ||
        !q.actualQSeqLenFlag || !q.actualSeqLenFlag || q.actualLenDimsQ != 1 || q.actualLenDimsKV != 1) {
        OP_LOGE(context->GetNodeName(), "Expected a packed A5 BF16/C8 single-segment decode.");
        return ge::GRAPH_FAILED;
    }
    geometry = {q.qTSize, static_cast<uint32_t>(q.s2Size), q.gSize,
                static_cast<uint32_t>(q.sparseBlockCount), q.scaleValue};
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetPrefetchFields(gert::TilingContext* context, const PackedQsfaGeometry& q,
                                  FusedPrefetchSFAParams& params)
{
    auto* attrs = context->GetAttrs();
    if (!attrs || !context->GetComputeNodeInfo()) return ge::GRAPH_FAILED;
    std::array<uint64_t, 5> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        const auto* p = attrs->GetInt(kFirstPrefetchAttr + i);
        if (!p || *p <= 0) return ge::GRAPH_FAILED;
        values[i] = static_cast<uint64_t>(*p);
    }
    const auto address = values[0];
    const auto hostRows = values[1];
    const auto hotRows = values[2];
    const auto blockRows = values[3];
    const auto stride = values[4];
    if (hostRows > UINT32_MAX || hotRows > UINT32_MAX || blockRows > hotRows ||
        hotRows % blockRows != 0 || stride < blockRows * kPackedBytes) {
        return ge::GRAPH_FAILED;
    }

    // The optional QSFA inputs may be omitted; resolve the four required trailing inputs.
    const auto n = context->GetComputeNodeInfo()->GetInputsNum();
    if (n < 4) return ge::GRAPH_FAILED;
    const auto* hot = context->GetInputShape(n - 4);
    const auto* src = context->GetInputShape(n - 3);
    const auto* dst = context->GetInputShape(n - 2);
    const auto* count = context->GetInputShape(n - 1);
    if (!hot || !src || !dst || !count) return ge::GRAPH_FAILED;
    const auto& h = hot->GetStorageShape();
    const auto& s = src->GetStorageShape();
    const auto& d = dst->GetStorageShape();
    const auto& c = count->GetStorageShape();
    if (h.GetDimNum() != 1 || h.GetDim(0) <= 0 ||
        s.GetDimNum() != 2 || s.GetDim(0) != q.rows || s.GetDim(1) != q.topk ||
        d.GetDimNum() != 2 || d.GetDim(0) != q.rows || d.GetDim(1) != q.topk ||
        c.GetDimNum() != 1 || c.GetDim(0) != q.rows) {
        return ge::GRAPH_FAILED;
    }
    const auto capacity = static_cast<uint64_t>(h.GetDim(0));
    if (capacity < blockRows * kPackedBytes ||
        hotRows / blockRows - 1 > (capacity - blockRows * kPackedBytes) / stride) {
        return ge::GRAPH_FAILED;
    }
    params.set_hostAddress(address);
    params.set_hostRows(static_cast<uint32_t>(hostRows));
    params.set_hotRows(static_cast<uint32_t>(hotRows));
    params.set_hotBlockRows(static_cast<uint32_t>(blockRows));
    params.set_hotStrideBytes(stride);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    PackedQsfaGeometry q{};
    if (ParsePackedQsfa(context, q) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    FusedPrefetchSFATilingDataMla tile;
    OP_CHECK_IF(SetPrefetchFields(context, q, tile.prefetch) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "Invalid source plans or mapped KV storage."),
                return ge::GRAPH_FAILED);
    auto& params = tile.attention.baseParams;
    params.set_batchSize(1);
    params.set_seqSize(q.kvRows);
    params.set_qSeqSize(q.rows);
    params.set_nNumOfQInOneGroup(q.heads);
    params.set_scaleValue(q.scale);
    params.set_outputLayout(QSFA_LAYOUT_TND);
    params.set_sparseMode(0);
    params.set_sparseBlockCount(q.topk);
    params.set_sparseBlockSize(1);
    params.set_dSizeVInput(kPackedBytes);
    params.set_isActualLenDimsNull(0);
    params.set_isActualLenDimsKVNull(0);
    params.set_actualLenDimsQ(1);
    params.set_actualLenDimsKV(1);
    params.set_returnSoftmaxLse(0);
    params.set_blockSize(0);
    params.set_maxBlockNumPerBatch(0);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t pairs = platform.GetCoreNumAic();
    const uint32_t aivs = fused_prefetch::kAivsPerPair * pairs;
    OP_CHECK_IF(pairs <= fused_prefetch::kCopyPairs || platform.GetCoreNumAiv() < aivs,
                OP_LOGE(context->GetNodeName(), "Insufficient MIX pairs for attention and prefetch."),
                return ge::GRAPH_FAILED);
    tile.attention.singleCoreParams.set_usedCoreNum(pairs - fused_prefetch::kCopyPairs);
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (!workspace || !raw || raw->GetCapacity() < tile.GetDataSize()) return ge::GRAPH_FAILED;
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(platform.CalcTschBlockDim(aivs, pairs, aivs));
    context->SetScheduleMode(1);
    context->SetTilingKey(GET_TPL_TILING_KEY(0U, 0U, QSFA_LAYOUT_TND, QSFA_LAYOUT_TND, V_TEMPLATE, 0U));
    tile.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tile.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

struct CompileInfo {};
ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
}  // namespace

IMPL_OP_OPTILING(FusedPrefetchSFA).Tiling(Tile).TilingParse<CompileInfo>(Parse);
}  // namespace optiling
