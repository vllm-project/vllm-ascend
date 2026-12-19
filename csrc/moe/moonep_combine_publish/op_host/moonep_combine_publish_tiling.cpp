// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_combine_publish_tiling.h"

namespace optiling {
namespace {
constexpr uint32_t kBlocks = 32;
constexpr uint32_t kMaxGroups = 4096;

ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* source = context->GetInputShape(0);
    const auto* destination = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* data = context->GetTilingData<MoonepCombinePublishTiling>();
    if (source == nullptr || destination == nullptr || attrs == nullptr || data == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto& src = source->GetStorageShape();
    const auto& dst = destination->GetStorageShape();
    if (src.GetDimNum() != 2 || dst.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    const auto source_rows = src.GetDim(0);
    const auto destination_rows = dst.GetDim(0);
    const auto hidden = src.GetDim(1);
    const auto* counts = context->GetOptionalInputShape(1);
    if (counts != nullptr && counts->GetStorageShape().GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    const auto groups = counts == nullptr ? 0 : counts->GetStorageShape().GetDim(0);
    constexpr auto limit = std::numeric_limits<uint32_t>::max();
    if (source_rows < 0 || source_rows > destination_rows || destination_rows > limit ||
        hidden <= 0 || hidden != dst.GetDim(1) || hidden > limit || groups < 0 || groups > kMaxGroups) {
        return ge::GRAPH_FAILED;
    }
    const auto* clear_tail = attrs->GetAttrPointer<bool>(0);
    auto* workspace = context->GetWorkspaceSizes(1);
    if (clear_tail == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *data = {static_cast<uint32_t>(source_rows), static_cast<uint32_t>(destination_rows),
             static_cast<uint32_t>(hidden), static_cast<uint32_t>(groups),
             kBlocks, counts != nullptr, *clear_tail};
    workspace[0] = 0;
    context->SetBlockDim(kBlocks);
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepCombinePublishCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepCombinePublish).Tiling(Tile).TilingParse<MoonepCombinePublishCompileInfo>(Parse);
}  // namespace optiling
