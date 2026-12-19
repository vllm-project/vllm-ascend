// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class MoonepCombineWeighted : public OpDef {
public:
    explicit MoonepCombineWeighted(const char* name) : OpDef(name)
    {
        const std::initializer_list<ge::DataType> bytes{ge::DT_UINT8, ge::DT_UINT8};
        const std::initializer_list<ge::Format> ndFormats{ge::FORMAT_ND, ge::FORMAT_ND};
        // The BF16 descriptor selects MTE. UDMA uses the existing byte view of
        // the same BF16 SHMEM storage. Neither descriptor copies the payload.
        this->Input("hidden_buf").ParamType(REQUIRED)
            .DataType({ge::DT_BF16, ge::DT_UINT8}).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("source_topk_weights_sk").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dst").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dup_groups").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dup_loffs").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Input("dup_counts").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("output_sh").ParamType(REQUIRED).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("sync_buffer").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("local_workspace").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Output("normalized_dst").ParamType(OPTIONAL).DataType(bytes).Format(ndFormats).UnknownShapeFormat(ndFormats);
        this->Attr("launch_config").AttrType(REQUIRED).ListInt();
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MoonepCombineWeighted);
}  // namespace ops
