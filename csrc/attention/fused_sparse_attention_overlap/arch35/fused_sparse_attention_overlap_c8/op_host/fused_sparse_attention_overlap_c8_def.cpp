// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Huawei Technologies Co., Ltd.

#include "register/op_def_registry.h"

namespace ops {
class FusedSparseAttentionOverlapC8 : public OpDef {
public:
    explicit FusedSparseAttentionOverlapC8(const char* name) : OpDef(name) {
        const std::initializer_list<ge::Format> formats{ge::FORMAT_ND, ge::FORMAT_ND};
        const std::initializer_list<ge::DataType> kv{ge::DT_INT8, ge::DT_FLOAT8_E4M3FN};
        const std::initializer_list<ge::DataType> q{ge::DT_BF16, ge::DT_BF16};
        const std::initializer_list<ge::DataType> ids{ge::DT_INT32, ge::DT_INT32};
        // No automatic copies of the writable Hot cache or mapped Host storage.
        Input("query").ParamType(REQUIRED).DataType(q).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("key").ParamType(REQUIRED).DataType(kv).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("sparse_indices").ParamType(REQUIRED).DataType(ids).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("hisparse_host_cache").ParamType(REQUIRED).DataType(kv).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("hisparse_plan").ParamType(REQUIRED).DataType(ids).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("actual_seq_lengths_query").ParamType(REQUIRED).DataType(ids).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Input("actual_seq_lengths_kv").ParamType(REQUIRED).DataType(ids).Format(formats).UnknownShapeFormat(formats).IgnoreContiguous();
        Attr("scale_value").AttrType(REQUIRED).Float();
        Output("attention_out").ParamType(REQUIRED).DataType(q).Format(formats).UnknownShapeFormat(formats);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true).DynamicShapeSupportFlag(true).NeedCheckSupportFlag(false);
        AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(FusedSparseAttentionOverlapC8);
}  // namespace ops
