// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include <cmath>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/c8_tiling_data.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context) {
    // A contiguous slice may share a larger allocation, notably the query-end view.
    for (size_t i = 0; i < 7; ++i) {
        const auto* input = context->GetInputShape(i);
        const auto* desc = context->GetInputDesc(i);
        if (input == nullptr || desc == nullptr) {
            return ge::GRAPH_FAILED;
        }
        const auto& shape = input->GetOriginShape();
        if (i >= 5) {
            // The packed TND overload accepts exactly one query end and one KV end.
            if (shape.GetDimNum() != 1 || shape.GetDim(0) != 1 || desc->GetDataType() != ge::DT_INT32) {
                return ge::GRAPH_FAILED;
            }
            continue;
        }
        if (shape.GetDimNum() != 3 || shape.GetDim(0) < 1 || shape.GetDim(0) > INT32_MAX ||
            ((i == 2 || i == 4) && desc->GetDataType() != ge::DT_INT32)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto kvType = context->GetInputDesc(1)->GetDataType();
    if (context->GetInputDesc(0)->GetDataType() != ge::DT_BF16 ||
        (kvType != ge::DT_INT8 && kvType != ge::DT_FLOAT8_E4M3FN) ||
        kvType != context->GetInputDesc(3)->GetDataType()) {
        return ge::GRAPH_FAILED;
    }
    const auto& query = context->GetInputShape(0)->GetOriginShape();
    const auto& key = context->GetInputShape(1)->GetOriginShape();
    const auto& indices = context->GetInputShape(2)->GetOriginShape();
    const auto& host = context->GetInputShape(3)->GetOriginShape();
    const auto& plan = context->GetInputShape(4)->GetOriginShape();
    const auto rows = query.GetDim(0);
    const auto heads = query.GetDim(1);
    const auto topk = indices.GetDim(2);
    if (heads < 1 || heads > 64 || query.GetDim(2) != 576 ||
        key.GetDim(1) != 1 || key.GetDim(2) != 656 || key.GetDim(0) < topk ||
        host.GetDim(1) != 1 || host.GetDim(2) != 656 ||
        indices.GetDim(0) != rows || indices.GetDim(1) != 1 || topk < 1 || topk > 2048 || topk % 8 != 0 ||
        plan.GetDim(0) != rows || plan.GetDim(1) != 1 || plan.GetDim(2) != topk + 8) {
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    const auto* scale = attrs == nullptr ? nullptr : attrs->GetFloat(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* workspace = context->GetWorkspaceSizes(1);
    auto* data = context->GetTilingData<FusedSparseAttentionOverlapC8TilingData>();
    if (scale == nullptr || !std::isfinite(*scale) || *scale <= 0 || platformInfo == nullptr ||
        workspace == nullptr || data == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t cores = platform.GetCoreNumAic();
    if (cores == 0) {
        return ge::GRAPH_FAILED;
    }
    // The verified eight-head launch uses graph capacity, never a host read of the runtime query end.
    if (heads == 8 && rows < cores) {
        cores = static_cast<uint32_t>(rows);
    }
    *data = {static_cast<uint32_t>(rows), static_cast<uint32_t>(key.GetDim(0)), static_cast<uint32_t>(heads),
             static_cast<uint32_t>(topk), static_cast<uint32_t>(host.GetDim(0)), static_cast<uint32_t>(plan.GetDim(2)),
             cores, *scale};
    context->SetTilingKey(0);
    context->SetBlockDim(platform.CalcTschBlockDim(2 * cores, cores, 2 * cores));
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedSparseAttentionOverlapC8).Tiling(Tiling);
}  // namespace optiling
