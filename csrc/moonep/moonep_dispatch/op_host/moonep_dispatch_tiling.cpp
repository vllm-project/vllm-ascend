// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_dispatch_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* input = context->GetInputDesc(0);
    const auto* dst = context->GetInputDesc(4);
    const auto* attrs = context->GetAttrs();
    const auto* list = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* data = context->GetTilingData<MoonepDispatchTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (input == nullptr || dst == nullptr || list == nullptr || list->GetSize() != 9 ||
        data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto input_dtype = input->GetDataType();
    const bool mxfp8 = input_dtype == ge::DT_FLOAT8_E4M3FN;
    const auto dst_dtype = dst->GetDataType();
    const bool udma = dst_dtype == ge::DT_UINT8;
    if ((!mxfp8 && input_dtype != ge::DT_BF16) || (!udma && dst_dtype != ge::DT_INT32)) {
        return ge::GRAPH_FAILED;
    }
    if (mxfp8 && (context->GetOptionalInputShape(1) == nullptr ||
                  context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    if (!mxfp8 && context->GetOptionalInputShape(7) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (udma && (context->GetOutputShape(5) == nullptr ||
                 (mxfp8 && context->GetOutputShape(2) == nullptr))) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = list->GetData();
    for (size_t i = 0; i < 8; ++i) {
        if (values[i] < 0 || values[i] > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
    }
    data->config.S = static_cast<uint32_t>(values[0]);
    data->config.H = static_cast<uint32_t>(values[1]);
    data->config.K = static_cast<uint32_t>(values[2]);
    data->config.R = static_cast<uint32_t>(values[3]);
    data->config.rank = static_cast<uint32_t>(values[4]);
    data->config.with_weights = static_cast<uint32_t>(values[5]);
    data->config.num_valid_tokens = static_cast<uint32_t>(values[6]);
    data->config.udma_dispatch_qp_count = static_cast<uint32_t>(values[7]);
    data->magic = udma ? static_cast<uint64_t>(values[8]) : 0;
    const auto blocks = ascend_moonep::kMoonEPAivNum;
    if (blocks == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blocks);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepDispatchCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepDispatch).Tiling(Tile).TilingParse<MoonepDispatchCompileInfo>(Parse);
}  // namespace optiling
