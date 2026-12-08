#include "custom_rope_cache_index_tiling.h"
#include <algorithm>
#include <limits>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c) {
    if (!c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputShape(1) ||
        !c->GetInputDesc(0) || !c->GetInputDesc(1) || !c->GetOutputShape(0) || !c->GetOutputDesc(0)) return ge::GRAPH_FAILED;
    const auto& x=c->GetInputShape(0)->GetStorageShape(); const auto& pos=c->GetInputShape(1)->GetStorageShape();
    const auto& out=c->GetOutputShape(0)->GetStorageShape(); const auto dtype=c->GetInputDesc(0)->GetDataType();
    if (x.GetDimNum()!=2 || pos.GetDimNum()!=2 || out.GetDimNum()!=3 ||
        (dtype!=ge::DT_BF16 && dtype!=ge::DT_FLOAT16 && dtype!=ge::DT_FLOAT) ||
        c->GetInputDesc(1)->GetDataType()!=ge::DT_INT64 || c->GetOutputDesc(0)->GetDataType()!=dtype) return ge::GRAPH_FAILED;
    const int64_t vocabulary=x.GetDim(0), width=x.GetDim(1), planes=pos.GetDim(0), tokens=pos.GetDim(1);
    const int64_t bytes=dtype==ge::DT_FLOAT ? 4 : 2;
    constexpr int64_t LIMIT=std::numeric_limits<int64_t>::max();
    if (vocabulary<=0 || width<=0 || width>4096 || planes<0 || tokens<0 ||
        (tokens>0 && planes>LIMIT/tokens) || vocabulary>LIMIT/(width*bytes)) return ge::GRAPH_FAILED;
    const int64_t count=planes*tokens, rowBytes=width*bytes;
    if (count>LIMIT/rowBytes || out.GetDim(0)!=planes || out.GetDim(1)!=tokens || out.GetDim(2)!=width) return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    const uint32_t cores=platform.GetCoreNumAiv(); if (!cores) return ge::GRAPH_FAILED;
    constexpr uint32_t INDEX_TILE=32, COPY_TILE_BYTES=4096;
    const int64_t tasks=count==0 ? 0 : (count-1)/INDEX_TILE+1;
    CustomRopeCacheIndexTilingData data;
    data.set_vocabulary(vocabulary); data.set_rowBytes(rowBytes); data.set_count(count);
    data.set_indexTile(INDEX_TILE); data.set_copyTile(COPY_TILE_BYTES);
    c->SetTilingKey(0); c->SetBlockDim(static_cast<uint32_t>(std::max<int64_t>(1,std::min<int64_t>(cores,tasks))));
    auto* workspace=c->GetWorkspaceSizes(1); auto* raw=c->GetRawTilingData();
    if (!workspace || !raw) return ge::GRAPH_FAILED;
    workspace[0]=0; data.SaveToBuffer(raw->GetData(),raw->GetCapacity()); raw->SetDataSize(data.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
struct CustomRopeCacheIndexCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
IMPL_OP_OPTILING(CustomRopeCacheIndex).Tiling(Tiling).TilingParse<CustomRopeCacheIndexCompileInfo>(Parse);
}
