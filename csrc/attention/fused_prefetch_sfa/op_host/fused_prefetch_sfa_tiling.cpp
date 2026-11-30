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
#include "../../kv_quant_sparse_flash_attention_vllm/op_host/qsfa_packed_decode.h"
#include "../op_kernel/fused_prefetch_sfa_template_tiling_key.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

using namespace AscendC;
namespace optiling {
namespace {
constexpr size_t kPrefetchAttrs = 14;  // QSFA attributes precede the six prefetch attributes.
constexpr uint32_t kCopyPairs = 4;
constexpr uint32_t kPackedBytes = 656;

ge::graphStatus SetPrefetchFields(gert::TilingContext* context, const PackedQsfaGeometry& q,
                                  FusedPrefetchSFABaseParamsMla& params)
{
    auto* attrs = context->GetAttrs();
    if (!attrs || !context->GetComputeNodeInfo()) return ge::GRAPH_FAILED;
    std::array<uint64_t, 6> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        const auto* p = attrs->GetInt(kPrefetchAttrs + i);
        if (!p || *p <= 0) return ge::GRAPH_FAILED;
        values[i] = static_cast<uint64_t>(*p);
    }
    const auto address = values[0];
    const auto hostRows = values[1];
    const auto hotRows = values[2];
    const auto blockRows = values[3];
    const auto stride = values[4];
    const auto pairs = values[5];
    if (hostRows > UINT32_MAX || hotRows > UINT32_MAX || blockRows > hotRows ||
        hotRows % blockRows != 0 || stride < blockRows * kPackedBytes || pairs != kCopyPairs) {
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
    params.set_prefetchHostAddress(address);
    params.set_prefetchHostRows(static_cast<uint32_t>(hostRows));
    params.set_prefetchHotRows(static_cast<uint32_t>(hotRows));
    params.set_prefetchBlockRows(static_cast<uint32_t>(blockRows));
    params.set_prefetchStrideBytes(stride);
    params.set_prefetchRows(q.rows);
    params.set_prefetchTopK(q.topk);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* context)
{
    if (!context) return ge::GRAPH_FAILED;
    PackedQsfaGeometry q{};
    if (ParsePackedQsfa(context, q) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    FusedPrefetchSFATilingDataMla tile;
    auto& params = tile.baseParams;
    OP_CHECK_IF(SetPrefetchFields(context, q, params) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "Invalid source plans or mapped KV storage."),
                return ge::GRAPH_FAILED);
    params.set_batchSize(1);
    params.set_seqSize(q.kvRows);
    params.set_qSeqSize(q.rows);
    params.set_nNumOfQInOneGroup(q.heads);
    params.set_scaleValue(q.scale);
    params.set_outputLayout(QSFA_LAYOUT_TND);
    params.set_sparseMode(0);
    params.set_sparseBlockCount(q.topk);
    params.set_dSizeVInput(kPackedBytes);
    params.set_isActualLenDimsNull(0);
    params.set_isActualLenDimsKVNull(0);
    params.set_returnSoftmaxLse(0);
    params.set_blockSize(0);
    params.set_maxBlockNumPerBatch(0);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t pairs = platform.GetCoreNumAic();
    OP_CHECK_IF(pairs <= kCopyPairs || platform.GetCoreNumAiv() < 2 * pairs,
                OP_LOGE(context->GetNodeName(), "Insufficient MIX pairs for attention and prefetch."),
                return ge::GRAPH_FAILED);
    tile.singleCoreParams.set_usedCoreNum(pairs - kCopyPairs);
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* raw = context->GetRawTilingData();
    if (!workspace || !raw || raw->GetCapacity() < tile.GetDataSize()) return ge::GRAPH_FAILED;
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    context->SetBlockDim(platform.CalcTschBlockDim(2 * pairs, pairs, 2 * pairs));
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
