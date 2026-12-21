// SPDX-License-Identifier: Apache-2.0
#include "register/op_def_registry.h"

namespace ops {
class Hy4KvQuantSparseFlashAttention : public OpDef {
public:
    explicit Hy4KvQuantSparseFlashAttention(const char* name) : OpDef(name) {
        // Packed C8 uses local IDs; raw cache bytes use logical token IDs. Both are int32.
        const std::initializer_list<ge::Format> tensor_format{ge::FORMAT_ND, ge::FORMAT_ND};
        Input("query").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_BF16})
            .Format(tensor_format).UnknownShapeFormat(tensor_format).AutoContiguous();
        Input("kv").ParamType(REQUIRED).DataType({ge::DT_FLOAT8_E4M3FN, ge::DT_UINT8})
            .Format(tensor_format).UnknownShapeFormat(tensor_format).AutoContiguous();
        Input("sparse_indices").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(tensor_format).UnknownShapeFormat(tensor_format).AutoContiguous();
        Input("sinks").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format(tensor_format).UnknownShapeFormat(tensor_format).AutoContiguous();
        Input("actual_seq_lengths_kv").ParamType(OPTIONAL).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(tensor_format).UnknownShapeFormat(tensor_format).AutoContiguous();
        Input("block_table").ParamType(OPTIONAL).DataType({ge::DT_INT32, ge::DT_INT32})
            .Format(tensor_format).UnknownShapeFormat(tensor_format).AutoContiguous();
        Attr("scale_value").AttrType(REQUIRED).Float();
        Output("attention_out").ParamType(REQUIRED).DataType({ge::DT_BF16, ge::DT_BF16})
            .Format(tensor_format).UnknownShapeFormat(tensor_format);

        OpAICoreConfig config;
        config.DynamicCompileStaticFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false);
        AICore().AddConfig("ascend950", config);
    }
};
OP_ADD(Hy4KvQuantSparseFlashAttention);
}  // namespace ops
