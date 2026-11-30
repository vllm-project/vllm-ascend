/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_prefetch_sfa_def.cpp
 * \brief
 */

#include "register/op_def_registry.h"

namespace ops {
class FusedPrefetchSFA : public OpDef {
public:
    explicit FusedPrefetchSFA(const char *name) : OpDef(name)
    {
        this->Input("query").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("key").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("value").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT8_E4M3FN}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("sparse_indices").ParamType(REQUIRED)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("key_dequant_scale").ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("value_dequant_scale").ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("block_table").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("actual_seq_lengths_query").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("actual_seq_lengths_kv").ParamType(OPTIONAL)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("prefetch_hot").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Input("prefetch_source").ParamType(REQUIRED)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("prefetch_destination").ParamType(REQUIRED)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Input("prefetch_counts").ParamType(REQUIRED)
            .DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).AutoContiguous();
        this->Output("attention_out").ParamType(REQUIRED)
            .DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
        this->Output("softmax_max").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("softmax_sum").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("prefetch_hot").ParamType(REQUIRED)
            .DataType({ge::DT_UINT8}).Format({ge::FORMAT_ND});
        this->Attr("scale_value").AttrType(REQUIRED).Float(1.0);
        this->Attr("key_quant_mode").AttrType(REQUIRED).Int(1);
        this->Attr("value_quant_mode").AttrType(REQUIRED).Int(1);
        this->Attr("sparse_block_size").AttrType(OPTIONAL).Int(1);
        this->Attr("layout_query").AttrType(OPTIONAL).String("BSND");
        this->Attr("layout_kv").AttrType(OPTIONAL).String("BSND");
        this->Attr("sparse_mode").AttrType(OPTIONAL).Int(3);     // 3:默认值，只计算下三角
        this->Attr("pre_tokens").AttrType(OPTIONAL).Int(INT64_MAX);
        this->Attr("next_tokens").AttrType(OPTIONAL).Int(INT64_MAX);
        this->Attr("attention_mode").AttrType(OPTIONAL).Int(0);
        this->Attr("quant_scale_repo_mode").AttrType(OPTIONAL).Int(1);
        this->Attr("tile_size").AttrType(OPTIONAL).Int(128);     // 128:默认值
        this->Attr("rope_head_dim").AttrType(OPTIONAL).Int(64);  // 64:默认值
        this->Attr("return_softmax_lse").AttrType(OPTIONAL).Bool(false);
        this->Attr("host_address").AttrType(REQUIRED).Int(0);
        this->Attr("host_rows").AttrType(REQUIRED).Int(0);
        this->Attr("hot_rows").AttrType(REQUIRED).Int(0);
        this->Attr("hot_block").AttrType(REQUIRED).Int(0);
        this->Attr("hot_stride_bytes").AttrType(REQUIRED).Int(0);
        this->Attr("prefetch_cube_groups").AttrType(REQUIRED).Int(0);
        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicFormatFlag(true).DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false).PrecisionReduceFlag(false);
        this->AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(FusedPrefetchSFA);
} // namespace ops
