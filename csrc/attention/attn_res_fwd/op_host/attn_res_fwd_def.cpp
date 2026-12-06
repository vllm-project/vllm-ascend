// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"
namespace ops {
template <bool EXPERT_ADD>
class AttnResFwdDef : public OpDef {
public:
    explicit AttnResFwdDef(const char *name) : OpDef(name) {
        for (const char *input : {"prefix_sum", "block_residual", "proj_weight", "norm_weight", "addend", "output_norm"}) {
            this->Input(input).ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        if constexpr (EXPERT_ADD) {
            this->Input("expert_addend").ParamType(REQUIRED).DataType({ge::DT_BF16})
                .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        }
        for (const char *output : {"hidden_states", "prefix_out"}) {
            AddOutput(output);
        }
        if constexpr (!EXPERT_ADD) {
            AddOutput("materialized");
        }
        this->Attr("norm_eps").AttrType(OPTIONAL).Float(1e-5f);
        this->Attr("need_backward").AttrType(OPTIONAL).Bool(false);
        this->Attr("valid_blocks").AttrType(REQUIRED).Int();
        this->Attr("block_token_stride").AttrType(REQUIRED).Int();
        this->Attr("block_write_idx").AttrType(OPTIONAL).Int(-1);
        this->Attr("output_norm_eps").AttrType(OPTIONAL).Float(0.0f);
        this->Attr("save_materialized").AttrType(OPTIONAL).Bool(false);
        this->Attr("mix").AttrType(OPTIONAL).Bool(true);
        this->Attr("fuse_add").AttrType(OPTIONAL).Bool(false);
        this->Attr("optimize_prefill").AttrType(OPTIONAL).Bool(false);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false)
            .ExtendCfgInfo("softsync.flag", "true").ExtendCfgInfo("opFile.value",
                EXPERT_ADD ? "attn_res_fwd_with_expert_add_apt" : "attn_res_fwd_apt");
        this->AICore().AddConfig("ascend950", config);
        this->AICore().AddConfig("ascend910_93", config);
        if constexpr (!EXPERT_ADD) {
            this->AICore().AddConfig("ascend910b", config);
        }
    }

private:
    void AddOutput(const char *name)
    {
        this->Output(name).ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
    }
};
using AttnResFwd = AttnResFwdDef<false>;
using AttnResFwdWithExpertAdd = AttnResFwdDef<true>;
OP_ADD(AttnResFwd);
OP_ADD(AttnResFwdWithExpertAdd);
}
