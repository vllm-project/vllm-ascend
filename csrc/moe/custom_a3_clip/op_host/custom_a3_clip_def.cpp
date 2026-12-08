#include "register/op_def_registry.h"
namespace ops {
class CustomA3Clip : public OpDef { public: explicit CustomA3Clip(const char* name):OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64}).Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

    this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT64}).Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("lower").AttrType(REQUIRED).Float(); this->Attr("upper").AttrType(REQUIRED).Float();
        this->Attr("lower_i").AttrType(REQUIRED).Int(); this->Attr("upper_i").AttrType(REQUIRED).Int();
    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true).DynamicFormatFlag(false).DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false)
        .ExtendCfgInfo("opFile.value","custom_a3_clip");
    this->AICore().AddConfig("ascend910_93",config);
} };
OP_ADD(CustomA3Clip);
}
