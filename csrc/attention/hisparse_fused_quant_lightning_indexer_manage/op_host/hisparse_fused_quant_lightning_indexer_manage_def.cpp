/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "register/op_def_registry.h"

#ifdef VLLM_HISPARSE_LIM_ARCH35
#include <vector>
#endif

namespace ops {
class HisparseFusedQuantLightningIndexerManage : public OpDef {
public:
    explicit HisparseFusedQuantLightningIndexerManage(const char *name) : OpDef(name)
    {
#ifdef VLLM_HISPARSE_LIM_ARCH35
        const std::vector<ge::Format> formats = {ge::FORMAT_ND};
        const std::vector<ge::DataType> ints = {ge::DT_INT32};
        this->Input("index_weights").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format(formats).IgnoreContiguous();
        this->Input("query_dequant_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format(formats);
        this->Input("query").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format(formats);
        this->Input("index_key_dequant_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format(formats).IgnoreContiguous();
        this->Input("index_key_cache").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format(formats).IgnoreContiguous();
        this->Input("index_block_table").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("resident_block_table").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("hot_block_table").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("actual_seq_lengths_query").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("actual_seq_lengths_key").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("num_valid_rows").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("is_first_fill").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("req_pool_entries").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Input("cache_slots_pool").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Attr("kv_block_size").AttrType(REQUIRED).Int();
        this->Attr("resident_hot_block_null_value").AttrType(REQUIRED).Int();
        this->Attr("key_stride").AttrType(REQUIRED).Int();
        this->Attr("scale_stride").AttrType(REQUIRED).Int();
        this->Attr("weight_stride").AttrType(REQUIRED).Int();
        this->Output("topk_src_ids").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Output("topk_dst_slots").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Output("topk_miss_counts").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Output("miss_src_ids").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Output("miss_dst_slots").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Output("miss_counts").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->Output("cache_slots_pool_out").ParamType(REQUIRED).DataType(ints).Format(formats);
        this->AICore().AddConfig("ascend950");
#else
        // CANN opbuild reads explicit input and output declarations for the schema.
        // C8: query/index_key_cache int8, index weights bf16, scales fp16
        this->Input("index_weights").ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("query_dequant_scale").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("query").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT8})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("index_key_dequant_scale").ParamType(REQUIRED)
            .DataTypeList({ge::DT_FLOAT16})
            .FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        this->Input("index_key_cache").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT8})
            .FormatList({ge::FORMAT_ND}).IgnoreContiguous();
        this->Input("index_block_table").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("resident_block_table").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("hot_block_table").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("actual_seq_lengths_query").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("actual_seq_lengths_key").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("num_valid_rows").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("is_first_fill").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("req_pool_entries").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();
        this->Input("cache_slots_pool").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32})
            .FormatList({ge::FORMAT_ND}).AutoContiguous();

        this->Output("topk_src_ids").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("topk_dst_slots").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("topk_miss_counts").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("miss_src_ids").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("miss_dst_slots").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("miss_counts").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});
        this->Output("cache_slots_pool_out").ParamType(REQUIRED)
            .DataTypeList({ge::DT_INT32}).FormatList({ge::FORMAT_ND});

        this->Attr("kv_block_size").AttrType(REQUIRED).Int();
        this->Attr("resident_hot_block_null_value").AttrType(REQUIRED).Int();
        this->Attr("key_stride").AttrType(REQUIRED).Int();
        this->Attr("scale_stride").AttrType(REQUIRED).Int();
        this->Attr("weight_stride").AttrType(REQUIRED).Int();

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true).DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false).PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("jitCompile.flag", "static_false,dynamic_false");
        this->AICore().AddConfig("ascend910b", config);
        this->AICore().AddConfig("ascend910_93", config);
#endif
    }
};
OP_ADD(HisparseFusedQuantLightningIndexerManage);
} // namespace ops
