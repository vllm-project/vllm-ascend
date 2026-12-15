/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hisparse_fused_scatter_copy_quant_sparse_flash_attention_def.cpp
 * \brief
 */

#include <vector>
#include "register/op_def_registry.h"

namespace ops {
class HisparseFusedScatterCopyQuantSparseFlashAttention : public OpDef {
public:
    explicit HisparseFusedScatterCopyQuantSparseFlashAttention(const char *name) : OpDef(name)
    {
        const std::vector<ge::DataType> queryTypes = {ge::DT_BF16, ge::DT_FLOAT16};
        const std::vector<ge::DataType> byteTypes = {ge::DT_INT8, ge::DT_INT8};
        const std::vector<ge::DataType> indexTypes = {ge::DT_INT32, ge::DT_INT32};
        const std::vector<ge::Format> formats = {ge::FORMAT_ND, ge::FORMAT_ND};

        this->Input("query").ParamType(REQUIRED).DataType(queryTypes).Format(formats).AutoContiguous();
        this->Input("hbm_kv_bytes").ParamType(REQUIRED).DataType(byteTypes).Format(formats).IgnoreContiguous();
        this->Input("dram_kv_bytes").ParamType(REQUIRED).DataType(byteTypes).Format(formats).IgnoreContiguous();
        for (const char *name : {"source_block_table", "resident_block_table", "hot_block_table"}) {
            this->Input(name).ParamType(REQUIRED).DataType(indexTypes).Format(formats).IgnoreContiguous();
        }
        for (const char *name : {"actual_seq_lengths_query", "actual_seq_lengths_key", "is_first_fill",
             "topk_src_ids", "topk_dst_slots", "topk_miss_counts", "copy_src_ids", "copy_dst_slots", "copy_counts"}) {
            this->Input(name).ParamType(REQUIRED).DataType(indexTypes).Format(formats).AutoContiguous();
        }
        this->Output("hbm_kv_bytes").ParamType(REQUIRED).DataType(byteTypes).Format(formats);
        this->Output("attention_out").ParamType(REQUIRED).DataType(queryTypes).Format(formats);
        this->Attr("scale_value").AttrType(REQUIRED).Float();
        for (const char *name : {"hbm_page_stride", "dram_page_stride", "source_table_stride",
             "resident_table_stride", "hot_table_stride"}) {
            this->Attr(name).AttrType(REQUIRED).Int();
        }
        this->Attr("resident_block_null_value").AttrType(REQUIRED).Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend950", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
    }
};

OP_ADD(HisparseFusedScatterCopyQuantSparseFlashAttention);
} // namespace ops
