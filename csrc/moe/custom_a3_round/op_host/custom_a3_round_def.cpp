#include "register/op_def_registry.h"
namespace ops {
class CustomA3Round : public OpDef { public: explicit CustomA3Round(const char* name):OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

    this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

    OpAICoreConfig config;
    config.DynamicCompileStaticFlag(true).DynamicFormatFlag(false).DynamicRankSupportFlag(true)
        .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false)
        .ExtendCfgInfo("opFile.value","custom_a3_round");
    this->AICore().AddConfig("ascend910_93",config);
} };
OP_ADD(CustomA3Round);
}
