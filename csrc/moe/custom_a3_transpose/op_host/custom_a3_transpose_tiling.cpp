#include "custom_a3_transpose_tiling.h"
#include <algorithm>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
namespace optiling {
static ge::graphStatus Tiling(gert::TilingContext* c) {
    if(!c->GetPlatformInfo() || !c->GetInputShape(0) || !c->GetInputDesc(0) || !c->GetOutputShape(0)) return ge::GRAPH_FAILED;
    const auto& x=c->GetInputShape(0)->GetStorageShape(); const auto& out=c->GetOutputShape(0)->GetStorageShape();
    const auto dtype=c->GetInputDesc(0)->GetDataType();
    if(x.GetDimNum()>8 || x.GetShapeSize()<0) return ge::GRAPH_FAILED;
    for(size_t i=0;i<x.GetDimNum();++i) if(x.GetDim(i)<0) return ge::GRAPH_FAILED;
    if(3!=2 && dtype!=ge::DT_FLOAT) return ge::GRAPH_FAILED;
    if(3==2 && dtype!=ge::DT_FLOAT && dtype!=ge::DT_INT32 && dtype!=ge::DT_INT64) return ge::GRAPH_FAILED;
    int64_t d0=0,d1=0,d2=0; int64_t tasks=(x.GetShapeSize()+1023)/1024;
    uint32_t tile=1024;
    if constexpr(3==0) {
        if(x.GetDimNum()!=3 || x.GetDim(2)<=0 || x.GetDim(2)>4096 || !c->GetInputShape(1)) return ge::GRAPH_FAILED;
        const auto& y=c->GetInputShape(1)->GetStorageShape();
        if(y.GetDimNum()!=3 || y.GetDim(0)!=1 || y.GetDim(1)!=x.GetDim(1) || y.GetDim(2)!=1) return ge::GRAPH_FAILED;
        d0=x.GetDim(0);d1=x.GetDim(1);d2=x.GetDim(2);tasks=d0*d1;tile=(d2+63)/64*64;
    }
    if constexpr(3==3) {
        if(x.GetDimNum()!=2 || x.GetDim(1)!=16 || out.GetDimNum()!=2 || out.GetDim(0)!=16 || out.GetDim(1)!=x.GetDim(0)) return ge::GRAPH_FAILED;
        d0=x.GetDim(0);d1=16;tasks=(d0+63)/64;tile=64;
    } else if(x!=out) return ge::GRAPH_FAILED;
    CustomA3TransposeTilingData data;
    data.set_total(x.GetShapeSize());data.set_dim0(d0);data.set_dim1(d1);data.set_dim2(d2);data.set_tile(tile);
    data.set_lower(0);data.set_upper(0);data.set_lowerI(0);data.set_upperI(0);
    if constexpr(3==2) {
        auto* attrs=c->GetAttrs();if(!attrs || !attrs->GetFloat(0) || !attrs->GetFloat(1) || !attrs->GetInt(2) || !attrs->GetInt(3)) return ge::GRAPH_FAILED;
        data.set_lower(*attrs->GetFloat(0));data.set_upper(*attrs->GetFloat(1));data.set_lowerI(*attrs->GetInt(2));data.set_upperI(*attrs->GetInt(3));
    }
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo()); const auto cores=platform.GetCoreNumAiv();if(!cores)return ge::GRAPH_FAILED;
    uint32_t blocks=std::max<int64_t>(1,std::min<int64_t>(cores,tasks));
    if((3==0 && d2%16!=0) || (3==3 && d0%16!=0) || dtype==ge::DT_INT64) blocks=1;
    c->SetBlockDim(blocks);c->SetTilingKey(0);auto* ws=c->GetWorkspaceSizes(1);auto* raw=c->GetRawTilingData();if(!ws || !raw)return ge::GRAPH_FAILED;
    ws[0]=0;data.SaveToBuffer(raw->GetData(),raw->GetCapacity());raw->SetDataSize(data.GetDataSize());return ge::GRAPH_SUCCESS;
}
struct CustomA3TransposeCompileInfo {};
static ge::graphStatus Parse(gert::TilingParseContext*) {return ge::GRAPH_SUCCESS;}
IMPL_OP_OPTILING(CustomA3Transpose).Tiling(Tiling).TilingParse<CustomA3TransposeCompileInfo>(Parse);
}
