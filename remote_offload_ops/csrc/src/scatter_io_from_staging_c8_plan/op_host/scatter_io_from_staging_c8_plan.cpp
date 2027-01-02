// SPDX-License-Identifier: Apache-2.0
#include "../op_kernel/scatter_io_from_staging_c8_plan_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
ge::graphStatus InferShape(gert::InferShapeContext* c)
{
    *c->GetOutputShape(0) = *c->GetInputShape(0);
    *c->GetOutputShape(1) = *c->GetInputShape(8);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDtype(gert::InferDataTypeContext* c)
{
    c->SetOutputDataType(0, c->GetInputDataType(0));
    c->SetOutputDataType(1, c->GetInputDataType(8));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling(gert::TilingContext* c)
{
    if (c == nullptr) return ge::GRAPH_FAILED;
    for (int i = 0; i < 9; ++i) {
        if (!c->GetInputShape(i) || !c->GetInputDesc(i) ||
            c->GetInputDesc(i)->GetDataType() != (i < 3 ? ge::DT_UINT8 : ge::DT_INT32)) {
            return ge::GRAPH_FAILED;
        }
    }
    const auto packed = c->GetInputShape(0)->GetStorageShape();
    const auto staging = c->GetInputShape(1)->GetStorageShape();
    const auto completion = c->GetInputShape(2)->GetStorageShape();
    const auto table = c->GetInputShape(3)->GetStorageShape();
    const auto offsets = c->GetInputShape(4)->GetStorageShape();
    const auto records = c->GetInputShape(5)->GetStorageShape();
    const auto queryOffsets = c->GetInputShape(6)->GetStorageShape();
    const auto routes = c->GetInputShape(7)->GetStorageShape();
    const auto prepared = c->GetInputShape(8)->GetStorageShape();
    if (table.GetDimNum() != 2 || table.GetDim(0) < 1 || table.GetDim(0) > 32 ||
        table.GetDim(1) < 1 || table.GetDim(1) > 2048) return ge::GRAPH_FAILED;
    const int64_t b = table.GetDim(0);
    if (packed.GetDimNum() != 3 || packed.GetDim(0) < 1 || packed.GetDim(0) > UINT32_MAX ||
        packed.GetDim(1) != 128 || packed.GetDim(2) != 656 ||
        staging.GetDimNum() != 2 || staging.GetDim(0) < 1 || staging.GetDim(0) > UINT32_MAX ||
        staging.GetDim(1) != 656 ||
        completion.GetDimNum() != 1 || completion.GetDim(0) < 64 ||
        offsets.GetDimNum() != 1 || offsets.GetDim(0) != b + 1 ||
        records.GetDimNum() != 2 || records.GetDim(0) < 1 || records.GetDim(0) > b * 8192 ||
        records.GetDim(1) != 3 || queryOffsets.GetDimNum() != 2 ||
        queryOffsets.GetDim(0) != b || queryOffsets.GetDim(1) != 5 ||
        routes.GetDimNum() != 1 || routes.GetDim(0) < 1 || routes.GetDim(0) > b * 8192 ||
        prepared.GetDimNum() != 3 || prepared.GetDim(0) != b * 4 ||
        prepared.GetDim(1) != 1 || prepared.GetDim(2) != 2304) return ge::GRAPH_FAILED;

    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    const auto cores = platform.GetCoreNumAiv();
    auto* data = c->GetTilingData<ScatterIoFromStagingC8PlanTilingData>();
    if (!data || cores == 0) return ge::GRAPH_FAILED;
    const auto* attrs = c->GetAttrs();
    const bool* resolve = attrs ? attrs->GetAttrPointer<bool>(0) : nullptr;
    data->usedCoreNum = cores;
    data->batchSize = b;
    data->hbmMaxBlocks = table.GetDim(1);
    data->physicalBlocks = packed.GetDim(0);
    data->stagingTokens = staging.GetDim(0);
    data->recordCapacity = records.GetDim(0);
    data->routeCapacity = routes.GetDim(0);
    data->resolveSlots = resolve == nullptr || *resolve;
    c->SetBlockDim(cores);
    c->GetWorkspaceSizes(1)[0] = 32;
    return ge::GRAPH_SUCCESS;
}

struct ScatterIoFromStagingC8PlanCompileInfo {};
ge::graphStatus ParseCompileInfo(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
}

namespace ops {
class ScatterIoFromStagingC8Plan : public OpDef {
public:
    explicit ScatterIoFromStagingC8Plan(const char* name) : OpDef(name)
    {
        for (const char* input : {"packed_hbm_kv", "hbm_staging", "completion"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        }
        for (const char* input : {"hbm_block_table", "offsets", "records", "query_offsets",
                 "routes", "prepared_slots"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        }
        this->Attr("resolve_slots").AttrType(OPTIONAL).Bool(true);
        this->Output("packed_hbm_kv_out").ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Output("resolved_slots").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(ScatterIoFromStagingC8Plan);
}

IMPL_OP_INFERSHAPE(ScatterIoFromStagingC8Plan)
    .InferShape(InferShape)
    .InferDataType(InferDtype);

namespace optiling {
IMPL_OP_OPTILING(ScatterIoFromStagingC8Plan)
    .Tiling(Tiling)
    .TilingParse<ScatterIoFromStagingC8PlanCompileInfo>(ParseCompileInfo);
}
