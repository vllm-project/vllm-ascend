// SPDX-License-Identifier: Apache-2.0
#include "fused_transpose_gated_rmsnorm_shape.h"
#include "fused_transpose_gated_rmsnorm_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "../kda_partition.h"

namespace optiling {
namespace {
ge::graphStatus tileKdaNorm(gert::TilingContext* context) {
    auto* attrs = context->GetAttrs();
    KdaNormDimensions p{};
    if (!readKdaNormDimensions(attrs, p) || p.capacity == 0) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    const auto* limit = attrs == nullptr ? nullptr : attrs->GetInt(7);
    if (platformInfo == nullptr || limit == nullptr || *limit <= 0) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t availableAiv = std::min<int64_t>(platform.GetCoreNumAiv(), *limit);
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
    const bool bs12 = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950 &&
        *silu == 0 && p.tokens == p.capacity && p.gateStride == width &&
        vllm_ascend::isKdaBs12Layout(p.tpSize, p.capacity, p.rankHeads, partition);
    if (bs12 && !weightFp32 && *eps == 1.0e-6f) {
        context->SetTilingKey(6);
    } else {
        context->SetTilingKey(bs12 ? (weightFp32 ? 4 : 5) : ((*silu != 0 ? 2 : 0) + (weightFp32 ? 1 : 0)));
    }
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(FusedTransposeGatedRmsnorm).Tiling(tileKdaNorm);
}  // namespace optiling
