// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_prefetch_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* source = context->GetInputShape(0);
    const auto* plan = context->GetInputShape(1);
    const auto* plan_desc = context->GetInputDesc(1);
    const auto* dest = context->GetOutputShape(0);
    const auto* attrs = context->GetAttrs();
    auto* data = context->GetTilingData<MoonepPrefetchTiling>();
    if (source == nullptr || plan == nullptr || plan_desc == nullptr || dest == nullptr ||
        attrs == nullptr || data == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& src = source->GetOriginShape();
    const auto& selection = plan->GetOriginShape();
    const auto& dst = dest->GetOriginShape();
    if (src.GetDimNum() != 3 || dst.GetDimNum() != 3 || selection.GetDimNum() != 1) {
        return ge::GRAPH_FAILED;
    }
    if (src.GetDim(0) <= 0 || src.GetDim(1) <= 0 || src.GetDim(2) <= 0 || dst.GetDim(0) <= 0 ||
        src.GetDim(1) != dst.GetDim(1) || src.GetDim(2) != dst.GetDim(2)) {
        return ge::GRAPH_FAILED;
    }
    const auto* blocks = attrs->GetAttrPointer<int64_t>(0);
    const auto* qp = attrs->GetAttrPointer<int64_t>(1);
    const auto* udma = attrs->GetAttrPointer<bool>(2);
    auto* workspace = context->GetWorkspaceSizes(1);
    if (blocks == nullptr || *blocks <= 0 || *blocks > std::numeric_limits<uint32_t>::max() ||
        qp == nullptr || *qp < -1 || udma == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto expected_dtype = *udma ? ge::DT_UINT8 : ge::DT_INT32;
    const auto plan_elements_per_id = *udma ? static_cast<int64_t>(sizeof(int32_t)) : 1;
    const int64_t plan_size = selection.GetDim(0);
    if (plan_desc->GetDataType() != expected_dtype || plan_size % plan_elements_per_id != 0 ||
        plan_size / plan_elements_per_id != dst.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }
    *data = {src.GetDim(0), src.GetDim(1), src.GetDim(2), dst.GetDim(0), *qp};
    context->SetBlockDim(static_cast<uint32_t>(*blocks));
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepPrefetchCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepPrefetch).Tiling(Tile).TilingParse<MoonepPrefetchCompileInfo>(Parse);
}  // namespace optiling
