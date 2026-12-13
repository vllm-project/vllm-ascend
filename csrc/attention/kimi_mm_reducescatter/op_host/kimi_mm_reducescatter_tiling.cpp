// SPDX-License-Identifier: Apache-2.0

#include <cstring>

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/kimi_mm_reducescatter_tiling_data.h"

namespace {
constexpr size_t kRank = 0;
constexpr size_t kRankCount = 1;
constexpr size_t kOutputRows = 2;
constexpr uint64_t kBf16Bytes = 2;

ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const int64_t rank = *attrs->GetInt(kRank);
    const int64_t rankCount = *attrs->GetInt(kRankCount);
    const int64_t outputRows = *attrs->GetInt(kOutputRows);
    if ((rankCount != 2 && rankCount != 4 && rankCount != 8) || rank < 0 || rank >= rankCount) {
        return ge::GRAPH_FAILED;
    }
    const auto& activation = context->GetInputShape(0)->GetOriginShape();
    const auto& weight = context->GetInputShape(1)->GetOriginShape();
    if (activation.GetDimNum() != 2 || weight.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    const int64_t m = activation.GetDim(0);
    const int64_t k = activation.GetDim(1);
    if (m <= 0 || outputRows < 0 || outputRows > (m - 1) / rankCount + 1 ||
        (m % rankCount != 0 && (rankCount != kKimiMaxRankCount || m <= kKimiTileRows)) ||
        (k != kKimiLocalInputSize && k != kKimiFullInputSize / rankCount) ||
        weight.GetDim(0) != k || weight.GetDim(1) != kKimiHiddenSize) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCoreNumAic() < kKimiCubeCores || platform.GetCoreNumAiv() < kKimiVectorCores) {
        return ge::GRAPH_FAILED;
    }
    const bool pipeline = rankCount != kKimiMaxRankCount || m > kKimiTileRows;
    const bool splitDecode = !pipeline && m > 256 && m <= 512;
    const auto route = splitDecode ? KimiMixRoute::Pipe2 : KimiMixRoute::FullDirectUb;
    const auto policy = splitDecode && m >= 320 ? KimiCubePolicy::SkewDeepRows : KimiCubePolicy::Compact;
    const uint32_t leftWidth = splitDecode ? 3072U : kKimiHiddenSize;
    const uint64_t slotBytes = KimiSlotBytes(rankCount);
    const uint64_t tileRows = pipeline ? rankCount * kKimiPipelinePanelRowsPerRank : m;
    const uint64_t columns = pipeline ? kKimiPipelinePanelWidth : (splitDecode ? kKimiHiddenSize - leftWidth : leftWidth);
    if (tileRows * columns * kBf16Bytes > slotBytes) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t readyOff = kKimiSlotCount * slotBytes;
    const KimiMmReducescatterTilingData tiling{
        static_cast<uint64_t>(m), static_cast<uint64_t>(outputRows), slotBytes, readyOff, readyOff + kKimiFlagHalfBytes,
        static_cast<uint32_t>(rank), static_cast<uint32_t>(rankCount), static_cast<uint32_t>(k),
        static_cast<uint32_t>(route), static_cast<uint32_t>(policy), leftWidth};
    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw->GetCapacity() < sizeof(tiling) || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::memcpy(raw->GetData(), &tiling, sizeof(tiling));
    raw->SetDataSize(sizeof(tiling));
    *workspace = 0;
    context->SetTilingKey(0);
    context->SetBlockDim(kKimiCubeCores);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

namespace {
struct CompileInfo {};

ge::graphStatus TilingParse(gert::TilingParseContext* context)
{
    return context->GetPlatformInfo() ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}
}  // namespace

IMPL_OP_OPTILING(KimiMmReducescatter).Tiling(Tiling).TilingParse<CompileInfo>(TilingParse);
