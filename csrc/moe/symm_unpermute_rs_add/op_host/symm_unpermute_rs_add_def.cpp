/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#include <register/op_def_registry.h>

namespace ops {

class SymmUnpermuteRsAdd : public OpDef {
public:
    explicit SymmUnpermuteRsAdd(const char* name) : OpDef(name)
    {
        this->Input("permuted_tokens")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("sorted_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("probs")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("shared_out")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("shared_ready_flag")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("peer_ptrs").AttrType(REQUIRED).ListInt();
        this->Attr("rank_idx").AttrType(REQUIRED).Int();
        this->Attr("num_ranks").AttrType(REQUIRED).Int();
        this->Attr("m_pad").AttrType(REQUIRED).Int();
        this->Attr("m_loc").AttrType(REQUIRED).Int();
        this->Attr("max_m_pad").AttrType(REQUIRED).Int();
        this->Attr("num_blocks").AttrType(OPTIONAL).Int(64);

        OpAICoreConfig regbaseCfg;
        regbaseCfg.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(false)
            .DynamicShapeSupportFlag(true)
            .ExtendCfgInfo("opFile.value", "symm_unpermute_rs_add");
        this->AICore().AddConfig("ascend950", regbaseCfg);
    }
};

OP_ADD(SymmUnpermuteRsAdd);

} // namespace ops
