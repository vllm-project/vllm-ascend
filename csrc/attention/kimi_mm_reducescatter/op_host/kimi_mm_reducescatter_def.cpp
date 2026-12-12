// SPDX-License-Identifier: Apache-2.0

#include "register/op_def_registry.h"

namespace ops {
class KimiMmReducescatter : public OpDef {
public:
    explicit KimiMmReducescatter(const char* name) : OpDef(name)
    {
        this->Input("activation").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_FRACTAL_NZ});
        this->Output("result").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        this->Output("scratch").ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Output("comm_state").ParamType(REQUIRED).DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Attr("rank").AttrType(REQUIRED).Int(0);
        this->Attr("rank_count").AttrType(REQUIRED).Int(8);
        this->Attr("output_rows").AttrType(REQUIRED).Int(0);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(KimiMmReducescatter);
}  // namespace ops
