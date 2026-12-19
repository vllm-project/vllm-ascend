// SPDX-License-Identifier: Apache-2.0
#include <limits>

#include "register/op_impl_registry.h"
#include "../op_kernel/moonep_planning_tiling.h"

namespace optiling {
namespace {
ge::graphStatus Tile(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    const auto* list = attrs == nullptr ? nullptr : attrs->GetListInt(0);
    auto* data = context->GetTilingData<MoonepPlanningTiling>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (list == nullptr || list->GetSize() != 16 || data == nullptr || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto* values = list->GetData();
    for (size_t i = 0; i < 15; ++i) {
        if (values[i] < 0 || values[i] > std::numeric_limits<uint32_t>::max()) {
            return ge::GRAPH_FAILED;
        }
    }
    if (values[13] > 1 || values[14] > 2) { return ge::GRAPH_FAILED; }
    data->config.rank = static_cast<uint32_t>(values[0]);
    data->config.world_size = static_cast<uint32_t>(values[1]);
    data->config.num_tokens = static_cast<uint32_t>(values[2]);
    data->config.num_topk = static_cast<uint32_t>(values[3]);
    data->config.num_experts = static_cast<uint32_t>(values[4]);
    data->config.num_max_tokens_per_rank = static_cast<uint32_t>(values[5]);
    data->config.num_prefetch_slots = static_cast<uint32_t>(values[6]);
    data->config.block_dim = static_cast<uint32_t>(values[7]);
    data->config.symmetric_tpe_offset = static_cast<uint32_t>(values[8]);
    data->config.symmetric_dup_rank_counts_offset = static_cast<uint32_t>(values[9]);
    data->config.source_dup_tokens_per_tile = static_cast<uint32_t>(values[10]);
    data->config.owner_reduce_tile_elems = static_cast<uint32_t>(values[11]);
    data->config.num_valid_tokens = static_cast<uint32_t>(values[12]);
    data->config.skip_source_dup = static_cast<uint8_t>(values[13]);
    data->config.load_stats_barrier_mode = static_cast<ascend_moonep::PlanningLoadStatsBarrierMode>(values[14]);
    data->extra = static_cast<uint64_t>(values[15]);
    const auto blocks = data->config.block_dim;
    if (blocks == 0) {
        return ge::GRAPH_FAILED;
    }
    constexpr uint32_t kPlanningUbBytes = 216 * 1024;
    if (context->SetLocalMemorySize(kPlanningUbBytes) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(blocks);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace

struct MoonepPlanningCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(MoonepPlanning).Tiling(Tile).TilingParse<MoonepPlanningCompileInfo>(Parse);
}  // namespace optiling
