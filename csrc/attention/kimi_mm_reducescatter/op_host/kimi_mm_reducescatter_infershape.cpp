// SPDX-License-Identifier: Apache-2.0

#include "exe_graph/runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/kimi_mm_reducescatter_tiling_data.h"

namespace {
constexpr size_t kRankCount = 1;
constexpr size_t kOutputRows = 2;

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto rankCount = *context->GetAttrs()->GetInt(kRankCount);
    const auto outputRows = *context->GetAttrs()->GetInt(kOutputRows);
    if ((rankCount != 2 && rankCount != 4 && rankCount != 8) || outputRows < 0) {
        return ge::GRAPH_FAILED;
    }
    auto* result = context->GetOutputShape(0);
    result->SetDimNum(2);
    // Even an empty output shard must participate in peer synchronization.
    result->SetDim(0, outputRows == 0 ? 1 : outputRows);
    result->SetDim(1, kKimiHiddenSize);
    auto* scratch = context->GetOutputShape(1);
    scratch->SetDimNum(1);
    scratch->SetDim(0, kKimiSlotCount * KimiSlotBytes(rankCount) + kKimiFlagRegionBytes);
    auto* state = context->GetOutputShape(2);
    state->SetDimNum(1);
    state->SetDim(0, sizeof(KimiMMReduceScatterComm));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_UINT8);
    context->SetOutputDataType(2, ge::DT_UINT8);
    return ge::GRAPH_SUCCESS;
}

}  // namespace

IMPL_OP_INFERSHAPE(KimiMmReducescatter).InferShape(InferShape).InferDataType(InferDataType);
