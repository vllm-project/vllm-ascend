// SPDX-License-Identifier: Apache-2.0
#include "mega_post_sfa_gate_shape.h"
#include "mega_post_sfa_gate_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>

namespace optiling {
static ge::graphStatus TilingMegaPostSfaGate(gert::TilingContext* context) {
    MegaPostSfaGateTilingData data;
    MegaPostGateDimensions p{};
    const auto* attn = context->GetInputShape(0);
    const auto* gate = context->GetInputShape(1);
    if (attn == nullptr || gate == nullptr || !ReadMegaPostGateDimensions(context->GetAttrs(), p) || p.oCap == 0 ||
        p.tLocal > attn->GetStorageShape().GetShapeSize() / p.tpSize / p.chunkSize ||
        p.gateCap > gate->GetStorageShape().GetShapeSize() / p.tpSize / p.chunkSize) {
        return ge::GRAPH_FAILED;
    }
    data.set_tLocal(static_cast<uint32_t>(p.tLocal));
    data.set_tpSize(static_cast<uint32_t>(p.tpSize));
    data.set_chunkSize(static_cast<uint32_t>(p.chunkSize));
    data.set_gateCap(static_cast<uint32_t>(p.gateCap));
    data.set_oCap(static_cast<uint32_t>(p.oCap));
    const int64_t rows = p.tpSize * p.oCap;
    const int64_t tiles = (p.chunkSize + 2047) / 2048;
    auto* platformInfo = context->GetPlatformInfo();
    const auto* attrs = context->GetAttrs();
    const auto* limit = attrs == nullptr ? nullptr : attrs->GetInt(5);
    if (platformInfo == nullptr || limit == nullptr || *limit <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t blockDim = std::min<int64_t>(rows, std::min<int64_t>(platform.GetCoreNumAiv(), *limit));
    if (blockDim <= 0 || rows * tiles > std::numeric_limits<uint32_t>::max() - blockDim) {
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
    // Only A5 has BS12 specializations. A3 always uses the UB-vector kernel.
    const bool isBs12 = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950 &&
                        p.tLocal == 48 && p.gateCap == 48 && p.oCap == 48 && p.chunkSize == 1536;
    const uint64_t key = isBs12 && p.tpSize == 8 ? 1 : (isBs12 && p.tpSize == 1 ? 2 : 0);
    context->SetTilingKey(key);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MegaPostSfaGate).Tiling(TilingMegaPostSfaGate);
}  // namespace optiling
