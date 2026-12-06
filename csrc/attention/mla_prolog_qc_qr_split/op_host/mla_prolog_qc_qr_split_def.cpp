#include "register/op_def_registry.h"

namespace ops {
class MlaPrologQcQrSplit : public OpDef {
public:
    explicit MlaPrologQcQrSplit(const char *name) : OpDef(name)
    {
        const std::vector<ge::DataType> bf16 = {ge::DT_BF16};
        const std::vector<ge::Format> nd = {ge::FORMAT_ND};
        this->Input("mm_uq_qr").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("rope_sin").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("rope_cos").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Output("qc").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd).AutoContiguous();
        this->Output("query_rope").ParamType(REQUIRED).DataType(bf16).Format(nd).UnknownShapeFormat(nd).AutoContiguous();
        this->Attr("num_heads").AttrType(REQUIRED).Int();
        this->Attr("dim_head").AttrType(REQUIRED).Int();
        this->Attr("dim_rope").AttrType(REQUIRED).Int();
        this->Attr("token_group").AttrType(OPTIONAL).Int(0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).ExtendCfgInfo("softsync.flag", "true");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MlaPrologQcQrSplit);
}
