// SPDX-License-Identifier: Apache-2.0
#include "../op_kernel/qmla_fast_meta_tiling.h"
#include "../schedule_shape.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* context)
{
    const auto& lengths = context->GetInputShape(0)->GetStorageShape();
    const auto& cu = context->GetInputShape(1)->GetStorageShape();
    const auto* used = context->GetOptionalInputShape(2);
    const auto* attrs = context->GetAttrs();
    const auto* heads = attrs->GetAttrPointer<int64_t>(0);
    const auto* grouped = attrs->GetAttrPointer<bool>(1);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const auto cores = platform.GetCoreNumAic();
    if (lengths.GetDimNum() != 1 || cu.GetDimNum() != 1 || !heads || !grouped ||
        cores == 0 || cores > qmla_meta::kMaxCubeCores) return ge::GRAPH_FAILED;
    const auto requests = lengths.GetDim(0);
    if (requests < 1 || requests > 65535 || cu.GetDim(0) != requests + 1 ||
        (used && (used->GetStorageShape().GetDimNum() != 1 || used->GetStorageShape().GetDim(0) != requests))) {
        return ge::GRAPH_FAILED;
    }
    auto* data = context->GetTilingData<QmlaFastMetaTilingData>();
    if (!data) return ge::GRAPH_FAILED;
    data->requests = static_cast<uint32_t>(requests);
    data->heads = static_cast<uint32_t>(*heads);
    data->cores = cores;
    data->scheduleCols = static_cast<uint32_t>(qmla_meta::scheduleCols(requests));
    data->sections = *grouped ? 0 : data->requests;
    context->SetBlockDim(1);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(QmlaFastMeta).Tiling(Tiling);
}  // namespace optiling
