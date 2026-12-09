// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <limits>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/packed_conv1d_tiling_data.h"

namespace optiling {
using namespace kda_packed_conv;

struct PackedConv1dCompileInfo {};

static ge::graphStatus TilePackedConv1d(gert::TilingContext* context)
{
    const auto* platformInfo = context->GetPlatformInfo();
    const auto* received = context->GetInputShape(0);
    const auto* state = context->GetInputShape(1);
    const auto* starts = context->GetInputShape(3);
    const auto* attrs = context->GetAttrs();
    auto* tiling = context->GetTilingData<PackedConv1dTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (platformInfo == nullptr || received == nullptr || state == nullptr ||
        starts == nullptr || attrs == nullptr || tiling == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& receivedShape = received->GetOriginShape();
    const auto& stateShape = state->GetOriginShape();
    const auto& startsShape = starts->GetOriginShape();
    if (receivedShape.GetDimNum() != 3 || stateShape.GetDimNum() != 3 || startsShape.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const auto* width = attrs->GetAttrPointer<int64_t>(0);
    const auto* indexStride = attrs->GetAttrPointer<int64_t>(1);
    const auto* stateStride0 = attrs->GetAttrPointer<int64_t>(2);
    const auto* stateStride1 = attrs->GetAttrPointer<int64_t>(3);
    if (width == nullptr || indexStride == nullptr || stateStride0 == nullptr || stateStride1 == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto soc = platform.GetSocVersion();
    const bool isA3 = soc == platform_ascendc::SocVersion::ASCEND910_93;
    const auto tp = receivedShape.GetDim(0);
    if ((!isA3 && soc != platform_ascendc::SocVersion::ASCEND950) ||
        (tp != 8 && !(isA3 && tp == 16)) || (*width != 4 && *width != 8)) {
        OP_LOGE(context->GetNodeName(), "Unsupported SoC, local TP or query width.");
        return ge::GRAPH_FAILED;
    }

    constexpr int64_t maxInt = std::numeric_limits<int32_t>::max();
    constexpr int64_t tilesPerRequest = kChannels / kTileWidth;
    const auto batch = startsShape.GetDim(0) - 1;
    const auto capacity = receivedShape.GetDim(1);
    const auto stateBlocks = stateShape.GetDim(0);
    const auto stateSlots = stateShape.GetDim(1);
    const int64_t maxVectorCores = isA3 ? 48 : 64;
    const int64_t availableCores = platform.GetCoreNumAiv();
    if (batch <= 0 || batch > maxInt / tilesPerRequest || capacity <= 0 || capacity > maxInt ||
        stateSlots < *width + 2 || stateSlots > maxInt || stateBlocks < 0 || stateBlocks > maxInt ||
        availableCores <= 0) {
        return ge::GRAPH_FAILED;
    }

    const auto* startsDesc = context->GetInputDesc(3);
    const auto* indicesDesc = context->GetInputDesc(4);
    const auto* acceptedDesc = context->GetInputDesc(5);
    if (startsDesc == nullptr || indicesDesc == nullptr || acceptedDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *tiling = {
        *indexStride, *stateStride0, *stateStride1,
        static_cast<int32_t>(batch), static_cast<int32_t>(capacity),
        static_cast<int32_t>(stateSlots), static_cast<int32_t>(stateBlocks),
        (startsDesc->GetDataType() == ge::DT_INT64 ? kQslI64 : 0u) |
            (indicesDesc->GetDataType() == ge::DT_INT64 ? kIndexI64 : 0u) |
            (acceptedDesc->GetDataType() == ge::DT_INT64 ? kAcceptedI64 : 0u),
        0,
    };
    context->SetBlockDim(std::min({maxVectorCores, availableCores, batch * tilesPerRequest}));
    const bool shortWindow = *width == 4;
    context->SetTilingKey(tp == 16 ? (shortWindow ? TILING_KEY_TP16_Q4 : TILING_KEY_TP16_Q8)
                                   : (shortWindow ? TILING_KEY_TP8_Q4 : TILING_KEY_TP8_Q8));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParsePackedConv1d([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CausalConv1dUpdatePackedQkvBeta)
    .Tiling(TilePackedConv1d)
    .TilingParse<PackedConv1dCompileInfo>(ParsePackedConv1d);
}  // namespace optiling
