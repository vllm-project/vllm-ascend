// C8 MTP 数学骨架来自仓内 sparse_tail_attention_mtp_c8；仅此算子启用远端 gather。
#include "a5_copy_sfa_mtp_c8_tiling.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"

namespace {
ge::graphStatus Tiling(gert::TilingContext* c) {
    const auto& q=c->GetInputShape(0)->GetStorageShape();
    const auto& table=c->GetInputShape(3)->GetStorageShape();
    const uint32_t b=table.GetDim(0);
    const auto& prepared=c->GetInputShape(2)->GetStorageShape();
    const auto& mirror=c->GetInputShape(8)->GetStorageShape();
    if (mirror.GetDimNum()!=2 || mirror.GetDim(0)<=0 || mirror.GetDim(1)<=0 ||
        mirror.GetDim(1)>UINT32_MAX || mirror.GetDim(1)%16) return ge::GRAPH_FAILED;
    const uint32_t width=prepared.GetDim(2);
    if (prepared.GetDim(0)!=b*4 || prepared.GetDim(1)!=1 || (width!=2304 && width!=2308))
        return ge::GRAPH_FAILED;
    if (!b || b>32 || q.GetDim(0)!=b*4 || (q.GetDim(1)!=32 && q.GetDim(1)!=64) || q.GetDim(2)!=576)
        return ge::GRAPH_FAILED;
    platform_ascendc::PlatformAscendC platform(c->GetPlatformInfo());
    optiling::A5CopySfaMtpC8TilingData d;
    auto& p=d.sfa.baseParams;
    p.set_batchSize(b); p.set_seqSize(width); p.set_qSeqSize(4);
    p.set_blockSize(128); p.set_maxBlockNumPerBatch(table.GetDim(1));
    p.set_actualLenDimsQ(b); p.set_actualLenDimsKV(0);
    p.set_scaleValue(*c->GetAttrs()->GetAttrPointer<float>(0));
    p.set_nNumOfQInOneGroup(q.GetDim(1)); p.set_outputLayout(1); p.set_sparseMode(3);
    p.set_sparseBlockSize(1); p.set_sparseBlockCount(width); p.set_dSizeVInput(656);
    p.set_isActualLenDimsNull(0); p.set_isActualLenDimsKVNull(1); p.set_returnSoftmaxLse(0);
    d.sfa.singleCoreParams.set_usedCoreNum(platform.GetCoreNumAic());
    d.sfa.innerSplitParams.set_mBaseSize(64); d.sfa.innerSplitParams.set_s2BaseSize(128);
    d.set_runtime(*c->GetAttrs()->GetAttrPointer<int64_t>(1));
    d.set_profile(*c->GetAttrs()->GetAttrPointer<int64_t>(2));
    const auto* updateMirror=c->GetAttrs()->GetAttrPointer<bool>(3);
    d.set_updateMirror(updateMirror ? *updateMirror : true);
    d.set_mirrorStride(mirror.GetDim(1));
    c->SetBlockDim(platform.CalcTschBlockDim(platform.GetCoreNumAiv(),
        platform.GetCoreNumAic(),platform.GetCoreNumAiv()));
    const auto* residentInput=c->GetAttrs()->GetAttrPointer<bool>(4);
    c->SetTilingKey(residentInput && *residentInput ? 2 : 1);
    auto* raw=c->GetRawTilingData();
    d.SaveToBuffer(raw->GetData(),raw->GetCapacity()); raw->SetDataSize(d.GetDataSize());
    // 每 query/subblock 独立 256B，最后 barrier 后汇总；不是远端注册区。
    c->GetWorkspaceSizes(1)[0]=platform.GetLibApiWorkSpaceSize()+b*(q.GetDim(1)/32)*8*256;
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Shape(gert::InferShapeContext* c) {
    const int64_t b=c->GetInputShape(3)->GetDim(0);
    *c->GetOutputShape(0)=*c->GetInputShape(1);
    *c->GetOutputShape(1)=*c->GetInputShape(8);
    *c->GetOutputShape(2)=*c->GetInputShape(7);
    *c->GetOutputShape(3)=gert::Shape({b*4,c->GetInputShape(0)->GetDim(1),512});
    *c->GetOutputShape(4)=gert::Shape({1}); *c->GetOutputShape(5)=gert::Shape({1});
    *c->GetOutputShape(6)=gert::Shape({b,4});
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus Types(gert::InferDataTypeContext* c) {
    const ge::DataType types[]={ge::DT_FLOAT8_E4M3FN,ge::DT_INT32,ge::DT_INT64,
        ge::DT_BF16,ge::DT_FLOAT,ge::DT_FLOAT,ge::DT_INT64};
    for (unsigned i=0;i<7;++i) c->SetOutputDataType(i,types[i]);
    return ge::GRAPH_SUCCESS;
}
}
namespace ops {
class A5CopySfaMtpC8 : public OpDef {
public:
    explicit A5CopySfaMtpC8(const char* name):OpDef(name) {
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        this->Input("packed_kv").ParamType(REQUIRED).DataType({ge::DT_FLOAT8_E4M3FN}).Format({ge::FORMAT_ND});
        for (const char* s:{"prepared_slots","block_table","actual_q","req_pool_entries"})
            this->Input(s).ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        for (const char* s:{"generation","ordering_ticket"})
            this->Input(s).ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Input("mirror").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Attr("scale").Float(); this->Attr("runtime").Int(); this->Attr("profile").Int();
        this->Attr("update_mirror").AttrType(OPTIONAL).Bool(true);
        this->Attr("resident_input").AttrType(OPTIONAL).Bool(false);
        this->Output("packed_out").ParamType(REQUIRED).DataType({ge::DT_FLOAT8_E4M3FN}).Format({ge::FORMAT_ND});
        this->Output("mirror_out").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("ticket_out").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        this->Output("attention_out").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        for (const char* s:{"softmax_max","softmax_sum"})
            this->Output(s).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("status").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false)
            .ExtendCfgInfo("aclnnSupport.value","support_aclnn");
        this->AICore().SetTiling(Tiling).AddConfig("ascend950",config);
    }
};
OP_ADD(A5CopySfaMtpC8);
}
IMPL_OP_INFERSHAPE(A5CopySfaMtpC8).InferShape(Shape).InferDataType(Types);
