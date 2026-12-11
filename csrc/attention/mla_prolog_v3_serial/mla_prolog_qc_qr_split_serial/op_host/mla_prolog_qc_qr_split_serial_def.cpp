// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "register/op_def_registry.h"

namespace ops {
class MlaPrologQcQrSplitSerial : public OpDef {
public:
    explicit MlaPrologQcQrSplitSerial(const char *name) : OpDef(name)
    {
        const std::vector<ge::DataType> inTypes = {ge::DT_BF16, ge::DT_INT32};
        const std::vector<ge::DataType> bf16 = {ge::DT_BF16, ge::DT_BF16};
        const std::vector<ge::DataType> fp32 = {ge::DT_FLOAT, ge::DT_FLOAT};
        const std::vector<ge::Format> nd = {ge::FORMAT_ND, ge::FORMAT_ND};
        this->Input("mm_uq_qr").ParamType(REQUIRED).DataType(inTypes).Format(nd).UnknownShapeFormat(nd);
        this->Input("rope_sin").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("rope_cos").ParamType(OPTIONAL).DataType(bf16).Format(nd).UnknownShapeFormat(nd);
        this->Input("dequant_scale_w").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
        this->Input("dequant_scale_x").ParamType(OPTIONAL).DataType(fp32).Format(nd).UnknownShapeFormat(nd);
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
    }
};
OP_ADD(MlaPrologQcQrSplitSerial);
} // namespace ops
