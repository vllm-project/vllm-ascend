// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
#include "register/op_def_registry.h"

namespace ops {
class MlaPrologNormSerial : public OpDef {
public:
    explicit MlaPrologNormSerial(const char* name)
        : OpDef(name)
    {
        const std::vector<ge::DataType> xTypes = {
            ge::DT_BF16, ge::DT_BF16, ge::DT_BF16,
            ge::DT_INT32, ge::DT_INT32, ge::DT_INT32,
        };
        const std::vector<ge::DataType> bf16(6, ge::DT_BF16);
        const std::vector<ge::DataType> int64(6, ge::DT_INT64);
        const std::vector<ge::DataType> fp32(6, ge::DT_FLOAT);
        const std::vector<ge::DataType> int8(6, ge::DT_INT8);
        const std::vector<ge::DataType> kvCacheTypes = {
            ge::DT_BF16, ge::DT_INT8, ge::DT_INT8,
            ge::DT_BF16, ge::DT_INT8, ge::DT_INT8,
        };
        const std::vector<ge::DataType> krCacheTypes = {
            ge::DT_BF16, ge::DT_INT8, ge::DT_BF16,
            ge::DT_BF16, ge::DT_INT8, ge::DT_BF16,
        };
        const std::vector<ge::Format> nd(6, ge::FORMAT_ND);

        this->Input("x").ParamType(REQUIRED).DataType(xTypes).Format(nd);
        this->Input("gamma_q").ParamType(REQUIRED).DataType(bf16).Format(nd);
        this->Input("gamma_kv").ParamType(REQUIRED).DataType(bf16).Format(nd);
        this->Input("sin").ParamType(OPTIONAL).DataType(bf16).Format(nd);
        this->Input("cos").ParamType(OPTIONAL).DataType(bf16).Format(nd);
        this->Input("index").ParamType(OPTIONAL).DataType(int64).Format(nd);
        this->Input("clip_alpha").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("smooth_scales").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("kv_cache").ParamType(REQUIRED).DataType(kvCacheTypes).Format(nd);
        this->Input("kr_cache").ParamType(REQUIRED).DataType(krCacheTypes).Format(nd);
        this->Input("dequant_scale_w").ParamType(OPTIONAL).DataType(fp32).Format(nd);
        this->Input("dequant_scale_x").ParamType(OPTIONAL).DataType(fp32).Format(nd);

        this->Output("normalized").ParamType(REQUIRED).DataType(bf16).Format(nd);
        this->Output("quantized").ParamType(REQUIRED).DataType(int8).Format(nd);
        this->Output("quant_scale").ParamType(REQUIRED).DataType(fp32).Format(nd);
        this->Output("kv_cache_out").ParamType(REQUIRED).DataType(kvCacheTypes).Format(nd);
        this->Output("kr_cache_out").ParamType(REQUIRED).DataType(krCacheTypes).Format(nd);

        for (const char* value :
             {"weight_quant_mode", "kv_cache_quant_mode", "tile_size"}) {
            this->Attr(value).AttrType(REQUIRED).Int();
        }
        this->Attr("eps_q").AttrType(REQUIRED).Float();
        this->Attr("eps_kv").AttrType(REQUIRED).Float();
        this->Attr("cache_mode").AttrType(REQUIRED).String();
        this->Attr("qc_qr_scale").AttrType(REQUIRED).Float();
        this->Attr("kc_scale").AttrType(REQUIRED).Float();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .ExtendCfgInfo("softsync.flag", "true");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
    }
};
OP_ADD(MlaPrologNormSerial);
} // namespace ops
