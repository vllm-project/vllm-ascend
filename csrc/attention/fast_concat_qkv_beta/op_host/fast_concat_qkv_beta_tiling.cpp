// SPDX-License-Identifier: Apache-2.0
#include "fast_concat_qkv_beta_shape.h"
#include "fast_concat_qkv_beta_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>

namespace optiling {
static ge::graphStatus TilingFastConcatQkvBeta(gert::TilingContext* context) {
    FastConcatQkvBetaTilingData data;
    const auto* qkv = context->GetInputShape(0);
    const auto* beta = context->GetInputShape(1);
    if (qkv == nullptr || beta == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& qkvShape = qkv->GetStorageShape();
    const auto& betaShape = beta->GetStorageShape();
    const auto betaWidth = GetFastConcatBetaWidth(qkvShape, betaShape);
    if (betaWidth == 0) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    const auto* attrs = context->GetAttrs();
    const auto* limit = attrs == nullptr ? nullptr : attrs->GetInt(0);
    if (platformInfo == nullptr || limit == nullptr || *limit <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    if (betaWidth == 6) {
        const auto socVersion = platform.GetSocVersion();
        if (socVersion != platform_ascendc::SocVersion::ASCEND910_93 &&
            socVersion != platform_ascendc::SocVersion::ASCEND910B) {
            return ge::GRAPH_FAILED;
        }
    }
    const int32_t rows = static_cast<int32_t>(qkvShape.GetDim(0));
    if (rows == 0) {
        return ge::GRAPH_FAILED;
    }
    data.set_rows(rows);
    data.set_qkvWidth(static_cast<int32_t>(qkvShape.GetDim(1)));
    data.set_betaWidth(static_cast<int32_t>(betaWidth));
    const int64_t blockDim = std::min<int64_t>(rows, std::min<int64_t>(platform.GetCoreNumAiv(), *limit));
    if (blockDim <= 0 || rows > std::numeric_limits<int32_t>::max() - blockDim) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    auto* raw = context->GetRawTilingData();
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || context->GetWorkspaceSizes(1) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 0;
    const bool isBs12 = rows == 384 && qkvShape.GetDim(1) == 4608 && betaWidth == 12;
    const bool paddedBeta = betaShape.GetDimNum() == 1;
    context->SetTilingKey(paddedBeta ? (isBs12 ? 2 : 3) : (isBs12 ? 1 : 0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FastConcatQkvBeta).Tiling(TilingFastConcatQkvBeta);
}  // namespace optiling
