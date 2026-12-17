// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_combine_weighted_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* hidden = context->GetInputDesc(0);
    const auto* attrs = context->GetAttrs();
    const auto* config = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* workspace = context->GetWorkspaceSizes(1);
    if (hidden == nullptr || config == nullptr || config->GetSize() != 7 || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto dtype = hidden->GetDataType();
    if (dtype != ge::DT_BF16 && dtype != ge::DT_UINT8) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = config->GetData();
    for (size_t i = 0; i < 6; ++i) {
        if (values[i] < 0 || values[i] > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto rank = static_cast<uint32_t>(values[0]);
    const auto world_size = static_cast<uint32_t>(values[1]);
    const auto tokens = static_cast<uint32_t>(values[2]);
    const auto hidden_size = static_cast<uint32_t>(values[3]);
    const auto topk = static_cast<uint32_t>(values[4]);
    const auto valid_tokens = static_cast<uint32_t>(values[5]);
    if (dtype == ge::DT_UINT8) {
        // UDMA Combine declares four outputs: output_sh and three auxiliary buffers.
        for (size_t i = 1; i < 4; ++i) {
            if (context->GetOutputShape(i) == nullptr) {
                return ge::GRAPH_FAILED;
            }
        }
        auto* data = context->GetTilingData<MoonepCombineUdmaWeightedTiling>();
        if (data == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *data = {};
        data->config.S = tokens;
        data->config.H = hidden_size;
        data->config.K = topk;
        data->config.R = world_size;
        data->config.rank = rank;
        data->config.num_valid_tokens = valid_tokens;
        data->invocation_magic = static_cast<uint64_t>(values[6]);
    } else {
        auto* data = context->GetTilingData<MoonepCombineWeightedTiling>();
        if (data == nullptr) {
            return ge::GRAPH_FAILED;
        }
        *data = {};
        data->config.rank = rank;
        data->config.world_size = world_size;
        data->config.num_tokens = tokens;
        data->config.hidden = hidden_size;
        data->config.num_topk = topk;
        data->config.block_dim = ascend_moonep::kMoonEPAivNum;
        data->config.num_valid_tokens = valid_tokens;
    }
    context->SetBlockDim(ascend_moonep::kMoonEPAivNum);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepCombineWeightedCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepCombineWeighted).Tiling(Tile).TilingParse<MoonepCombineWeightedCompileInfo>(Parse);
}  // namespace optiling
