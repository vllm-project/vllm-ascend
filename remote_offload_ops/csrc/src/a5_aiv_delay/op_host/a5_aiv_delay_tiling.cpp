// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "a5_aiv_delay_tiling.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto* delay = context->GetAttrs()->GetAttrPointer<int64_t>(0);
    const int64_t cores = platform_ascendc::PlatformAscendC(
        context->GetPlatformInfo()).GetCoreNumAiv();
    if (delay == nullptr || *delay < 0 || cores <= 0) return ge::GRAPH_FAILED;
    A5AivDelayTilingData data;
    data.set_delayUs(*delay);
    context->SetBlockDim(cores);
    context->SetTilingKey(1);
    auto* raw = context->GetRawTilingData();
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    context->GetWorkspaceSizes(1)[0] = 32;
    return ge::GRAPH_SUCCESS;
}
struct CompileInfo {};
ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
}  // namespace

IMPL_OP_OPTILING(A5AivDelay)
    .Tiling(Tiling)
    .TilingParse<CompileInfo>(Parse);
}  // namespace optiling
