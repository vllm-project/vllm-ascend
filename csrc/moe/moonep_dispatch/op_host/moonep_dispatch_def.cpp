// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepDispatch : public OpDef {
public:
    explicit MoonepDispatch(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> bytes{
            ge::DT_UINT8, ge::DT_UINT8, ge::DT_UINT8, ge::DT_UINT8};
        const std::initializer_list<ge::Format> ndFormats{
            ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND};
        // Variants are ordered BF16/MTE, BF16/UDMA, MXFP8/MTE, MXFP8/UDMA.
        this->Input("input").ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E4M3FN})
            .Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("input_scales").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("row_bound").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("weights").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dst").ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_UINT8, ge::DT_INT32, ge::DT_UINT8})
            .Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dup_groups").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dup_loffs").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dup_counts").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("output").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("output_scales").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("packed_input").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("hidden_buf").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("weights_buf").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("sync_buffer").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Attr("launch_config").AttrType(REQUIRED).ListInt();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepDispatch);
}  // namespace ops
