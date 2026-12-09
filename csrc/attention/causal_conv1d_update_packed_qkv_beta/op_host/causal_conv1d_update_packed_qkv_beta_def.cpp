// SPDX-License-Identifier: Apache-2.0
#include <initializer_list>

#include "register/op_def_registry.h"

namespace ops {
class CausalConv1dUpdatePackedQkvBeta : public OpDef {
public:
    explicit CausalConv1dUpdatePackedQkvBeta(const char* name) : OpDef(name)
    {
        this->Input("received").ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->Input("convState").ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        this->Input("weight").ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        this->Input("queryStartLoc").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32, ge::DT_INT64}).FormatList({ge::FORMAT_ND});
        this->Input("convStateIndices").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32, ge::DT_INT64}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        this->Input("numAcceptedTokens").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32, ge::DT_INT64}).FormatList({ge::FORMAT_ND});
        for (const char* output : {"y", "betaOut"}) {
            this->Output(output).ParamType(REQUIRED)
                .DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND});
        }
        // Matching the input name tells ACLNN that this output aliases the state.
        this->Output("convState").ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16}).FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        this->Attr("maxQueryLen").AttrType(REQUIRED).Int();
        this->Attr("cacheIndexStride").AttrType(REQUIRED).Int();
        this->Attr("stateStride0").AttrType(REQUIRED).Int();
        this->Attr("stateStride1").AttrType(REQUIRED).Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .DynamicRankSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("opFile.value", "causal_conv1d_update_packed_qkv_beta_apt");
        this->AICore().AddConfig("ascend910_93", config);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(CausalConv1dUpdatePackedQkvBeta);
}  // namespace ops
