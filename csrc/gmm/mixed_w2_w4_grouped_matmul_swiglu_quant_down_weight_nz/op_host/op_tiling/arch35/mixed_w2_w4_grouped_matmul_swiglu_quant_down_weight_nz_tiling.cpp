/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <vector>

#include "log/log.h"
#include "err/ops_err.h"
#include "op_host/tiling_base.h"
#include "platform/platform_infos_def.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include "../../../op_kernel/arch35/mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_tiling_data.h"
#include "mixed_w2_w4_grouped_matmul_swiglu_quant_down_weight_nz_tiling_builders.h"

namespace optiling {
struct MixedW2W4CompileInfo {
    uint64_t ubSize_ = 0;
    uint32_t aicNum_ = 0;
    uint32_t aivNum_ = 0;
    uint64_t l1Size_ = 0;
    uint64_t l0CSize_ = 0;
    int32_t npuArch_ = 0;
};

ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForMixedW2W4(gert::TilingParseContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto* info = context->GetCompiledInfo<MixedW2W4CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, info);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    info->aicNum_ = platform.GetCoreNumAic();
    info->aivNum_ = platform.GetCoreNumAiv();
    info->npuArch_ = static_cast<int32_t>(platform.GetCurNpuArch());
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, info->ubSize_);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, info->l1Size_);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, info->l0CSize_);
    return ge::GRAPH_SUCCESS;
}

namespace {
using namespace MixedW2W4GroupedMatmulSwigluQuantDownWeightNz;

constexpr size_t X_INDEX = 0;
constexpr size_t GATE_UP_WEIGHT_INDEX = 1;
constexpr size_t GATE_UP_NORM_SCALE_INDEX = 3;
constexpr size_t DOWN_WEIGHT_INDEX = 4;
constexpr size_t DOWN_NORM_SCALE_INDEX = 6;
constexpr size_t GROUP_LIST_INDEX = 8;
constexpr size_t SWIGLU_VARIANT_ATTR_INDEX = 0;
constexpr uint32_t BATCH_MODE_SCHEDULE = 1;

uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
    if (alignment == 0 || value > std::numeric_limits<uint64_t>::max() - (alignment - 1)) {
        throw std::overflow_error("workspace alignment overflow");
    }
    return (value + alignment - 1) / alignment * alignment;
}

uint64_t CheckedMultiply(uint64_t lhs, uint64_t rhs)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::overflow_error("size calculation overflow");
    }
    return lhs * rhs;
}

bool CopyBlob(uint8_t* destination, size_t destinationBytes, const std::vector<uint8_t>& source)
{
    if (source.size() != destinationBytes) {
        return false;
    }
    std::copy_n(source.data(), source.size(), destination);
    return true;
}

uint64_t GetW4ExpertCount(uint64_t expertCount, uint64_t k, uint64_t n, uint64_t weightBytes)
{
    // Each expert contributes K*N/4 bytes for W2 or twice that for W4.
    // The public packed-weight contract requires exact concatenation without
    // trailing capacity padding, so shape metadata suffices even for device
    // route bitmaps. Do not read bitmap data or introduce a D2H synchronization.
    const uint64_t w2ExpertBytes = CheckedMultiply(k, n) / 4;
    const uint64_t allW2Bytes = CheckedMultiply(expertCount, w2ExpertBytes);
    if (w2ExpertBytes == 0 || weightBytes < allW2Bytes || weightBytes - allW2Bytes > allW2Bytes ||
        (weightBytes - allW2Bytes) % w2ExpertBytes != 0) {
        throw std::invalid_argument("packed weight byte length is not a valid W2/W4 mixture");
    }
    return (weightBytes - allW2Bytes) / w2ExpertBytes;
}

ge::graphStatus TilingMixedW2W4GroupedMatmulSwigluQuantDownWeightNz(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* xStorageShape = context->GetInputShape(X_INDEX);
    const auto* gateWeightStorageShape = context->GetInputShape(GATE_UP_WEIGHT_INDEX);
    const auto* gateScaleStorageShape = context->GetInputShape(GATE_UP_NORM_SCALE_INDEX);
    const auto* downWeightStorageShape = context->GetInputShape(DOWN_WEIGHT_INDEX);
    const auto* downScaleStorageShape = context->GetInputShape(DOWN_NORM_SCALE_INDEX);
    const auto* groupListStorageShape = context->GetInputShape(GROUP_LIST_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gateWeightStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gateScaleStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, downWeightStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, downScaleStorageShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, groupListStorageShape);

    const gert::Shape& xShape = xStorageShape->GetOriginShape();
    const gert::Shape& gateWeightShape = gateWeightStorageShape->GetOriginShape();
    const gert::Shape& gateScaleShape = gateScaleStorageShape->GetOriginShape();
    const gert::Shape& downWeightShape = downWeightStorageShape->GetOriginShape();
    const gert::Shape& downScaleShape = downScaleStorageShape->GetOriginShape();
    const gert::Shape& groupListShape = groupListStorageShape->GetOriginShape();
    OP_CHECK_IF(xShape.GetDimNum() != 2 || gateWeightShape.GetDimNum() != 1 ||
                    downWeightShape.GetDimNum() != 1 || gateScaleShape.GetDimNum() != 2 ||
                    downScaleShape.GetDimNum() != 2 || groupListShape.GetDimNum() != 1,
                OP_LOGE(context->GetNodeName(), "invalid input rank while generating tiling"),
                return ge::GRAPH_FAILED);

    const int64_t mValue = xShape.GetDim(0);
    const int64_t kValue = xShape.GetDim(1);
    const int64_t expertCountValue = groupListShape.GetDim(0);
    const int64_t nValue = gateScaleShape.GetDim(1);
    const int64_t dValue = downScaleShape.GetDim(1);
    const int64_t gateWeightBytesValue = gateWeightShape.GetDim(0);
    const int64_t downWeightBytesValue = downWeightShape.GetDim(0);
    OP_CHECK_IF(mValue <= 0 || kValue <= 0 || expertCountValue <= 0 || nValue <= 0 || dValue <= 0,
                OP_LOGE(context->GetNodeName(), "tiling requires positive M, K, E, N and D"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(kValue % 64 != 0 || nValue % 128 != 0 || dValue % 32 != 0 ||
                    gateWeightBytesValue <= 0 || downWeightBytesValue <= 0,
                OP_LOGE(context->GetNodeName(), "invalid K/N/D alignment or packed weight byte length"),
                return ge::GRAPH_FAILED);

    const auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* swigluVariantPtr = attrs->GetAttrPointer<int64_t>(SWIGLU_VARIANT_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, swigluVariantPtr);
    OP_CHECK_IF(*swigluVariantPtr < 0 || *swigluVariantPtr > 2,
                OP_LOGE(context->GetNodeName(), "swiglu_variant must be 0, 1 or 2, but got %ld", *swigluVariantPtr),
                return ge::GRAPH_FAILED);

    try {
        const uint64_t m = static_cast<uint64_t>(mValue);
        const uint64_t k = static_cast<uint64_t>(kValue);
        const uint64_t expertCount = static_cast<uint64_t>(expertCountValue);
        const uint64_t n = static_cast<uint64_t>(nValue);
        const uint64_t d = static_cast<uint64_t>(dValue);
        const uint64_t hidden = n / 2;
        const uint64_t gateW4Count = GetW4ExpertCount(expertCount, k, n,
                                                    static_cast<uint64_t>(gateWeightBytesValue));
        const uint64_t downW4Count = GetW4ExpertCount(expertCount, hidden, d,
                                                    static_cast<uint64_t>(downWeightBytesValue));
        const uint64_t stageMask = (gateW4Count < expertCount ? STAGE_GATE_W2 : 0) |
                                   (gateW4Count > 0 ? STAGE_GATE_W4 : 0) |
                                   (downW4Count < expertCount ? STAGE_DOWN_W2 : 0) |
                                   (downW4Count > 0 ? STAGE_DOWN_W4 : 0);
        const uint64_t quantizedHiddenBytes = CheckedMultiply(m, hidden);
        const uint64_t hiddenScaleBytes = quantizedHiddenBytes / 32;
        const uint64_t quantizedHiddenOffset = 0;
        const uint64_t hiddenScaleOffset = AlignUp(quantizedHiddenBytes, WORKSPACE_ALIGNMENT);
        OP_CHECK_IF(hiddenScaleBytes > std::numeric_limits<uint64_t>::max() - hiddenScaleOffset,
                    OP_LOGE(context->GetNodeName(), "workspace size overflow"), return ge::GRAPH_FAILED);
        const uint64_t userWorkspaceBytes = AlignUp(hiddenScaleOffset + hiddenScaleBytes, WORKSPACE_ALIGNMENT);

        MixedW2W4GroupedMatmulSwigluQuantDownWeightNz::TilingData tilingData {};
        tilingData.header = TilingDataHeader {
            TILING_MAGIC,
            TILING_VERSION,
            expertCount,
            m,
            k,
            n,
            d,
            TILING_BYTES,
            stageMask,
            static_cast<uint64_t>(*swigluVariantPtr),
            quantizedHiddenOffset,
            quantizedHiddenBytes,
            hiddenScaleOffset,
            hiddenScaleBytes,
            userWorkspaceBytes,
            0,
        };
        // Short-circuit before calling a builder: an unused branch must not
        // perform tiling search/validation or reject an otherwise legal shape.
        // Disabled payloads remain zero; fixed offsets and total size are kept.
        OP_CHECK_IF(((stageMask & STAGE_GATE_W2) != 0 &&
                     !CopyBlob(tilingData.gateW2Tiling, sizeof(tilingData.gateW2Tiling),
                               BuildGateW2TilingBlob(k, n))) ||
                        ((stageMask & STAGE_GATE_W4) != 0 &&
                         !CopyBlob(tilingData.gateW4Tiling, sizeof(tilingData.gateW4Tiling),
                                   BuildGateW4TilingBlob(k, n))) ||
                        ((stageMask & STAGE_DOWN_W2) != 0 &&
                         !CopyBlob(tilingData.downW2Tiling, sizeof(tilingData.downW2Tiling),
                                   BuildDownW2TilingBlob(hidden, d))) ||
                        ((stageMask & STAGE_DOWN_W4) != 0 &&
                         !CopyBlob(tilingData.downW4Tiling, sizeof(tilingData.downW4Tiling),
                                   BuildDownW4TilingBlob(hidden, d))),
                    OP_LOGE(context->GetNodeName(), "component tiling payload size mismatch"),
                    return ge::GRAPH_FAILED);

        auto* rawTilingData = context->GetRawTilingData();
        OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
        OP_CHECK_IF(rawTilingData->GetData() == nullptr || rawTilingData->GetCapacity() < sizeof(tilingData),
                    OP_LOGE(context->GetNodeName(), "raw tiling buffer capacity is smaller than %zu", sizeof(tilingData)),
                    return ge::GRAPH_FAILED);
        std::copy_n(reinterpret_cast<const uint8_t*>(&tilingData), sizeof(tilingData),
                    reinterpret_cast<uint8_t*>(rawTilingData->GetData()));
        rawTilingData->SetDataSize(sizeof(tilingData));

        size_t* workspaceSizes = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
        OP_CHECK_IF(userWorkspaceBytes > std::numeric_limits<size_t>::max() - SYSTEM_WORKSPACE_BYTES,
                    OP_LOGE(context->GetNodeName(), "workspace size exceeds size_t"), return ge::GRAPH_FAILED);
        workspaceSizes[0] = static_cast<size_t>(SYSTEM_WORKSPACE_BYTES + userWorkspaceBytes);
        const auto* compiledInfo = context->GetCompileInfo<MixedW2W4CompileInfo>();
        OP_CHECK_NULL_WITH_CONTEXT(context, compiledInfo);
        // 每个逻辑 Block 需要 1 个 AIC 与 2 个 AIV；用可用资源决定实际启动核数。
        const uint64_t blockDim = std::min<uint64_t>(compiledInfo->aicNum_, compiledInfo->aivNum_ / 2);
        OP_CHECK_IF(blockDim == 0, OP_LOGE(context->GetNodeName(), "device core count is zero"),
                    return ge::GRAPH_FAILED);
        context->SetBlockDim(static_cast<uint32_t>(blockDim));
        context->SetScheduleMode(BATCH_MODE_SCHEDULE);
        return ge::GRAPH_SUCCESS;
    } catch (const std::exception& error) {
        OP_LOGE(context->GetNodeName(), "failed to generate tiling: %s", error.what());
        return ge::GRAPH_FAILED;
    }
}
} // namespace

IMPL_OP_OPTILING(MixedW2W4GroupedMatmulSwigluQuantDownWeightNz)
    .Tiling(TilingMixedW2W4GroupedMatmulSwigluQuantDownWeightNz)
    .TilingParse<MixedW2W4CompileInfo>(TilingPrepareForMixedW2W4);
} // namespace optiling
