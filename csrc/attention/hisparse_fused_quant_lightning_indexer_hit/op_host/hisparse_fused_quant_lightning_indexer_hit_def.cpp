/** Copyright (c) 2026 Huawei Technologies Co., Ltd. */
#include "register/op_def_registry.h"
#include <vector>

namespace ops {
class HisparseFusedQuantLightningIndexerHit : public OpDef {
public:
    explicit HisparseFusedQuantLightningIndexerHit(const char *name) : OpDef(name)
    {
        const std::vector<ge::Format> denseFormat = {ge::FORMAT_ND};
        const std::vector<ge::DataType> ints = {ge::DT_INT32};
#ifdef VLLM_HISPARSE_QLIH_ARCH22
        this->Input("index_weights").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format(denseFormat).AutoContiguous();
        this->Input("query_dequant_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format(denseFormat);
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format(denseFormat);
        this->Input("index_key_dequant_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16}).Format(denseFormat).IgnoreContiguous();
        this->Input("index_key_cache").ParamType(REQUIRED)
            .DataType({ge::DT_INT8}).Format(denseFormat).IgnoreContiguous();
#else
        this->Input("index_weights").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format(denseFormat).IgnoreContiguous();
        this->Input("query_dequant_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format(denseFormat);
        this->Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT8_E4M3FN}).Format(denseFormat);
        this->Input("index_key_dequant_scale").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format(denseFormat).IgnoreContiguous();
        this->Input("index_key_cache").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format(denseFormat).IgnoreContiguous();
#endif
        this->Input("index_block_table").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("resident_block_table").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("hot_block_table").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("actual_seq_lengths_query").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("actual_seq_lengths_key").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("num_valid_rows").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("is_first_fill").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("req_pool_entries").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("cache_slots_pool").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("req_epochs").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("row_state").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("evict_slots").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("evict_counts").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("used_slot_bitmap").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Input("slot_src_pool").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Attr("kv_block_size").AttrType(REQUIRED).Int();
        this->Attr("resident_hot_block_null_value").AttrType(REQUIRED).Int();
        this->Attr("key_stride").AttrType(REQUIRED).Int();
        this->Attr("scale_stride").AttrType(REQUIRED).Int();
        this->Attr("weight_stride").AttrType(REQUIRED).Int();
        this->Attr("stage").AttrType(REQUIRED).Int();
        this->Output("used_slot_bitmap_out").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("score_keys").ParamType(REQUIRED).DataType({ge::DT_UINT16}).Format(denseFormat);
        this->Output("snapshot").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("topk_src_ids").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("topk_dst_slots").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("topk_miss_counts").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("miss_src_ids").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("miss_dst_slots").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
        this->Output("miss_counts").ParamType(REQUIRED).DataType(ints).Format(denseFormat);
#ifdef VLLM_HISPARSE_QLIH_ARCH22
        this->AICore().AddConfig("ascend910_93");
#else
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(HisparseFusedQuantLightningIndexerHit);
} // namespace ops
