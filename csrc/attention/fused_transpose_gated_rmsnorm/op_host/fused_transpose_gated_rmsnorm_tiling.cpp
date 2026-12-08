// SPDX-License-Identifier: Apache-2.0
#include "fused_transpose_gated_rmsnorm_shape.h"
#include "fused_transpose_gated_rmsnorm_tiling.h"
#include "../../aiv_tiling.h"
#include "../kda_partition.h"

namespace optiling {
namespace {
ge::graphStatus tileKdaNorm(gert::TilingContext* context) {
    auto* attrs = context->GetAttrs();
    KdaNormDimensions p{};
    if (!readKdaNormDimensions(attrs, p) || p.capacity == 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t availableAiv = getAvailableAivCores(context, 7);
    const auto* eps = attrs->GetAttrPointer<float>(5);
    const auto* silu = attrs->GetInt(6);
    const auto* x = context->GetInputShape(0);
    const auto* gate = context->GetInputShape(1);
    const auto* weight = context->GetInputShape(2);
    const auto* weightDesc = context->GetInputDesc(2);
    if (availableAiv <= 0 || eps == nullptr || silu == nullptr || (*silu != 0 && *silu != 1) ||
        x == nullptr || gate == nullptr || weight == nullptr || weightDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const auto width = p.rankHeads * 128;
    if (x->GetStorageShape().GetShapeSize() < p.tpSize * p.tokens * width ||
        gate->GetStorageShape().GetShapeSize() < (p.capacity * p.tpSize - 1) * p.gateStride + width ||
        weight->GetStorageShape().GetShapeSize() != 128) {
        return ge::GRAPH_FAILED;
    }

    const auto partition = vllm_ascend::partitionKdaTokens(p.capacity, p.tpSize, availableAiv);
    FusedTransposeGatedRmsnormTilingData data;
    data.set_tpSize(static_cast<int32_t>(p.tpSize));
    data.set_capacity(static_cast<int32_t>(p.capacity));
    data.set_tokens(static_cast<int32_t>(p.tokens));
    data.set_rankHeads(static_cast<int32_t>(p.rankHeads));
    data.set_chunksPerRank(static_cast<int32_t>(partition.chunksPerRank));
    data.set_tokensPerChunk(static_cast<int32_t>(partition.tokensPerChunk));
    data.set_gateStride(static_cast<int32_t>(p.gateStride));
    data.set_eps(*eps);
    auto* raw = context->GetRawTilingData();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (raw == nullptr || raw->GetCapacity() < data.GetDataSize() || workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    workspace[0] = 0;
    context->SetBlockDim(partition.blocks);
    const bool weightFp32 = weightDesc->GetDataType() == ge::DT_FLOAT;
    const bool fp32Bs12 = weightFp32 && *silu == 0 && p.tokens == p.capacity && p.gateStride == width &&
        vllm_ascend::isKdaBs12Layout(p.tpSize, p.capacity, p.rankHeads, partition);
    context->SetTilingKey(fp32Bs12 ? 4 : ((*silu != 0 ? 2 : 0) + (weightFp32 ? 1 : 0)));
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(FusedTransposeGatedRmsnorm).Tiling(tileKdaNorm);
}  // namespace optiling
