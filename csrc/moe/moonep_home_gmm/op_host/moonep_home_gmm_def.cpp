// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepHomeGmm : public OpDef {
public:
    explicit MoonepHomeGmm(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> activations{ge::DT_BF16, ge::DT_FLOAT8_E4M3FN};
        const std::initializer_list<ge::DataType> bytes{ge::DT_UINT8, ge::DT_UINT8};
        const std::initializer_list<ge::Format> ndFormats{ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("x").ParamType(REQUIRED).DataType(activations).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("weight").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("weight_scale").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("x_scale").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("counts").ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64}).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("out").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Attr("launch_config").AttrType(REQUIRED).ListInt();
        this->Attr("transposed").AttrType(REQUIRED).Bool();
        this->Attr("nz").AttrType(REQUIRED).Bool();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepHomeGmm);
}  // namespace ops
