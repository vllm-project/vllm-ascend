#include "register/op_def_registry.h"

namespace ops {
class MlaPrologNorm : public OpDef {
public:
    explicit MlaPrologNorm(const char* name)
        : OpDef(name)
    {
        const std::vector<ge::DataType> bf16 = {ge::DT_BF16};
        const std::vector<ge::DataType> int64 = {ge::DT_INT64};
        const std::vector<ge::DataType> fp32 = {ge::DT_FLOAT};
        const std::vector<ge::DataType> int8 = {ge::DT_INT8};
        const std::vector<ge::DataType> cache = {ge::DT_BF16, ge::DT_INT8};
        const std::vector<ge::Format> nd = {ge::FORMAT_ND};
        for (const char* value : {"x", "gamma_q", "gamma_kv"}) {
            this->Input(value).ParamType(REQUIRED).DataTypeList(bf16).Format(nd);
        }
        this->Input("sin").ParamType(OPTIONAL).DataTypeList(bf16).Format(nd);
        this->Input("cos").ParamType(OPTIONAL).DataTypeList(bf16).Format(nd);
        this->Input("index").ParamType(OPTIONAL).DataTypeList(int64).Format(nd);
        this->Input("clip_alpha").ParamType(OPTIONAL).DataTypeList(fp32).Format(nd);
        this->Input("smooth_scales").ParamType(OPTIONAL).DataTypeList(fp32).Format(nd);
        this->Input("kv_cache").ParamType(REQUIRED).DataTypeList(cache).Format(nd);
        this->Input("kr_cache").ParamType(REQUIRED).DataTypeList(cache).Format(nd);
        this->Output("normalized").ParamType(REQUIRED).DataTypeList(bf16).Format(nd);
        this->Output("quantized").ParamType(REQUIRED).DataTypeList(int8).Format(nd);
        this->Output("quant_scale").ParamType(REQUIRED).DataTypeList(fp32).Format(nd);
        this->Output("kv_cache_out").ParamType(REQUIRED).DataTypeList(cache).Format(nd);
        this->Output("kr_cache_out").ParamType(REQUIRED).DataTypeList(cache).Format(nd);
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
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(MlaPrologNorm);
} // namespace ops
